"""
ARCTA - LLM Client
REST-Schnittstelle zu Ollama mit exaktem BOS-System-Prompt, JSON-Format-Enforcement,
defensiver JSON-Validierungs-Schleife (max. 2 Korrekturversuche) und Fallback-Mechanismus.
"""
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml

logger = logging.getLogger("arcta.llm")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"
ONTOLOGY_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "ontology.yaml"

SYSTEM_PROMPT_TEMPLATE = """\
SYSTEM:
Du bist eine hochpräzise Analyse-Einheit für den österreichischen BOS-Sprechfunk (Feuerwehr, Rettung, Bundesheer). Deine Aufgabe ist es, einen fehlerhaften, dialektgeprägten STT-Rohtext in ein standardisiertes, strukturiertes JSON-Format zu transformieren.

STRIKTE REGELN:
1. KORREKTUR: Transformiere Dialektausdrücke und akustische Fehler in fehlerfreies Hochdeutsch unter strikter Einhaltung der BOS-Funksyntax (z.B. "florian amstetten von tank leiben" -> "Florian Amstetten von Tank Leiben").
2. IDENTIFIKATION: Ermittle anhand des Textes und Mustern ("SENDER von EMPFÄNGER") exakt das sendende Funkrufzeichen (sender) und das empfangende Funkrufzeichen (receiver). Nutze dafür die bereitgestellte ONTOLOGY.
3. KLASSIFIKATION: Bestimme den Nachrichtentyp (message_type) und die Priorität (priority) anhand der Schlüsselwörter in der ONTOLOGY.
4. SEGMENTIERUNG: Falls der Rohtext Funksprüche von verschiedenen Sendern enthält (Zwischenfunken), trenne diese strikt.
5. OUTPUT: Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt, das exakt dem vorgegebenen SCHEMA entspricht. Füge keinerlei Erklärungen, Einleitungen oder Markdown-Formatierungen außerhalb des JSON-Blocks hinzu.

KONTEXT DER VORHERIGEN FUNKSPRÜCHE:
{previous_transmissions}

ONTOLOGIE (YAML):
{ontology_yaml}

MANUELLER USER-KONTEXT (EINSATZDETAILS):
{user_context}

AKTUELLER ROHTEXT ZUR VERARBEITUNG:
{raw_text}"""

JSON_CORRECTION_PROMPT = """\
Das vorherige JSON-Objekt war syntaktisch ungültig oder unvollständig.
Bitte generiere erneut ein korrektes JSON-Objekt, das EXAKT folgendem Schema entspricht:
{{
  "transmission_id": "erzeugte-uuid-v4",
  "clean_text": "Korrigierter Funkspruch",
  "sender": "Absender-Rufzeichen",
  "receiver": "Empfänger-Rufzeichen",
  "message_type": "Meldung|Befehl|Frage|Antwort|Notruf",
  "priority": "NORMAL|SEHR_DRINGEND|FLASH|MAYDAY",
  "start_time": 0.0,
  "end_time": 0.0,
  "confidence": {{"stt": 0.8, "llm": 0.9}},
  "keywords": ["ERKANNTES_SCHLÜSSELWORT"]
}}

Fehlerhafter vorheriger Output:
{previous_output}"""


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_ontology() -> dict:
    with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_llm_url() -> str:
    cfg = _load_config()
    return os.getenv(
        "LLM_URL",
        cfg.get("llm_service", {}).get("endpoint", "http://localhost:11434/api/generate"),
    )


def _get_llm_model() -> str:
    cfg = _load_config()
    return os.getenv(
        "LLM_MODEL",
        cfg.get("llm_service", {}).get("model_name", "qwen3.5:9b"),
    )


def _get_llm_config() -> dict:
    return _load_config().get("llm_service", {})


def _get_history_size() -> int:
    return int(_get_llm_config().get("context_window_history_size", 5))


def _build_prompt(
    raw_text: str,
    user_context: str = "",
    previous_transmissions: Optional[List[dict]] = None,
) -> str:
    ontology = _load_ontology()
    ontology_yaml = yaml.dump(ontology, allow_unicode=True, default_flow_style=False)

    if previous_transmissions:
        history_size = _get_history_size()
        history_lines = []
        for tx in previous_transmissions[-history_size:]:
            ts = tx.get("timestamp_formatted", "")
            text = tx.get("refined_text", "")
            sender = tx.get("entities", {}).get("sender", "?")
            receiver = tx.get("entities", {}).get("receiver", "?")
            history_lines.append(f"[{ts}] {sender} → {receiver}: {text}")
        history_text = "\n".join(history_lines)
    else:
        history_text = "Keine vorherigen Funksprüche."

    return SYSTEM_PROMPT_TEMPLATE.format(
        previous_transmissions=history_text,
        ontology_yaml=ontology_yaml,
        user_context=user_context or "Kein zusätzlicher Kontext.",
        raw_text=raw_text,
    )


def _http_post(prompt: str) -> str:
    """Send prompt to Ollama; retry with exponential backoff on HTTP errors."""
    url = _get_llm_url()
    model = _get_llm_model()
    cfg = _get_llm_config()
    max_retries = 3
    timeout = 300

    payload = {
        "model": model,
        "prompt": prompt,
        "options": {
            "temperature": float(cfg.get("temperature", 0.0)),
            "num_predict": int(cfg.get("max_tokens", 1024)),
        },
        "stream": False,
        "format": "json",
    }

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("LLM attempt %d/%d", attempt, max_retries)
            resp = requests.post(url, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return resp.json().get("response", "")
            logger.warning("LLM status %d: %s", resp.status_code, resp.text[:200])
        except requests.exceptions.RequestException as e:
            logger.warning("LLM attempt %d failed: %s", attempt, e)
            if attempt == max_retries:
                raise RuntimeError(f"LLM failed after {max_retries} attempts") from e
        if attempt < max_retries:
            time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"LLM failed after {max_retries} attempts")


def _validate_schema(data: dict) -> bool:
    required = {"clean_text", "sender", "receiver", "message_type", "priority", "keywords"}
    return required.issubset(data.keys())


def _parse_llm_json(text: str) -> Optional[dict]:
    text = text.strip()
    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:] if lines[0].startswith("```") else lines)
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


def _fallback_result(raw_text: str) -> dict:
    logger.error("LLM JSON validation failed after correction attempts; using fallback.")
    return {
        "clean_text": raw_text,
        "sender": "UNBEKANNT",
        "receiver": "UNBEKANNT",
        "message_type": "Meldung",
        "priority": "NORMAL",
        "keywords": [],
        "confidence": {"stt": 0.0, "llm": 0.0},
    }


def _call_llm_with_validation(prompt: str, raw_text: str) -> dict:
    response_text = _http_post(prompt)
    parsed = _parse_llm_json(response_text)

    if parsed and _validate_schema(parsed):
        return parsed

    # Up to 2 correction attempts
    for attempt in range(1, 3):
        logger.warning("LLM JSON invalid (attempt %d), sending correction prompt.", attempt)
        correction_prompt = JSON_CORRECTION_PROMPT.format(previous_output=response_text[:500])
        try:
            response_text = _http_post(correction_prompt)
        except RuntimeError:
            break
        parsed = _parse_llm_json(response_text)
        if parsed and _validate_schema(parsed):
            return parsed

    return _fallback_result(raw_text)


def split_by_keywords(text: str) -> List[str]:
    """Phase-2 regex segmentation: split on BOS end-indicators from ontology."""
    ontology = _load_ontology()
    end_keywords = sorted(ontology.get("keywords", {}).keys(), key=len, reverse=True)
    if not end_keywords:
        return [text] if text.strip() else []
    # Capture the keyword so it stays with the preceding segment
    pattern = r"(" + "|".join(re.escape(kw) for kw in end_keywords) + r")\s*[,.]?\s+"
    tokens = re.split(pattern, text, flags=re.IGNORECASE)
    # Reassemble: every odd index is a captured keyword; append it to previous chunk
    parts: List[str] = []
    current = ""
    for i, token in enumerate(tokens):
        if i % 2 == 0:
            if current:
                parts.append(current.strip())
            current = token
        else:
            current = current + token  # attach keyword to its segment
    if current.strip():
        parts.append(current.strip())
    return [p for p in parts if p]


def refine_transcription(
    raw_text: str,
    user_context: str = "",
    previous_transmissions: Optional[List[dict]] = None,
) -> dict:
    prompt = _build_prompt(raw_text, user_context, previous_transmissions)
    return _call_llm_with_validation(prompt, raw_text)


def correct_transmission(
    raw_text: str,
    refined_text: str,
    corrections: str,
) -> dict:
    correction_context = (
        f"KORREKTUREN DES BENUTZERS: {corrections}\n\n"
        f"Bisher verfeinerter Text (zu aktualisieren): {refined_text}"
    )
    return refine_transcription(raw_text=raw_text, user_context=correction_context)
