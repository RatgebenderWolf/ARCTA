"""
ARCTA - LLM Client
REST-Schnittstelle zu Ollama mit Prompt-Injektion (Ontology + Session-Kontext).
"""
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml

logger = logging.getLogger("arcta.llm")

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"
ONTOLOGY_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "ontology.yaml"


def _load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_ontology() -> dict:
    with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_llm_url() -> str:
    cfg = _load_config()
    url = os.getenv("LLM_URL", cfg.get("services", {}).get("llm_url", "http://localhost:11434/api/generate"))
    return url


def _get_llm_model() -> str:
    cfg = _load_config()
    model = os.getenv("LLM_MODEL", cfg.get("services", {}).get("llm_model", "qwen3.5:9b"))
    return model


def _get_max_retries() -> int:
    cfg = _load_config()
    return int(cfg.get("audio", {}).get("max_retries", 3))


def _get_timeout() -> int:
    cfg = _load_config()
    return int(cfg.get("audio", {}).get("request_timeout", 300))


SYSTEM_PROMPT = """Du bist ein Spezialist für taktischen Sprechfunk (Feuerwehr, Rettung, Bundesheer).
Deine Aufgabe: Korrigiere Rohtranskripte nach folgenden Regeln:

1. Dialektfehler und Falschschreibungen in Hochdeutsch korrigieren.
2. Funksyntax gemäß Ontology identifizieren: [Empfänger] VON [Absender], Schlüsselwörter markieren.
3. Sender und Empfänger aus dem Text extrahieren.
4. Die folgenden möglichen Parteien sind bekannt (falls angegeben, bevorzugt verwenden): {known_parties}
5. Einsatzbezeichnung: {operation_name}
6. Datum: {date}

Funksyntax-Ontologie:
{ontology_text}

Bisheriger Session-Verlauf:
{session_history}

Zusätzlicher Benutzer-Kontext:
{user_context}

Entscheidend: Antwort NUR als gültiges JSON ohne Markdown-Formatierung.
JSON Format:
{{
  "refined_text": "Korrigierter Funkspruch",
  "sender": "Absender",
  "receiver": "Empfänger",
  "keywords": ["ERKANNTES_SCHLÜSSELWORT"],
  "notes": "ggf. Anmerkungen"
}}
"""

CORRECTION_PROMPT = """Du bist ein Spezialist für taktischen Sprechfunk.
Der Benutzer hat Entitäten korrigiert. Bitte aktualisiere den folgenden Funkspruch entsprechend.

Korrekturen:
{corrections}

Funksyntax-Ontologie:
{ontology_text}

Original Funkspruch (raw): {raw_text}
Bisheriger verfeinerter Text: {refined_text}

Antwort NUR als gültiges JSON:
{{
  "refined_text": "Aktualisierter Funkspruch",
  "sender": "Absender",
  "receiver": "Empfänger",
  "keywords": ["SCHLÜSSELWORT"],
  "notes": "Änderungshinweis"
}}
"""


def _build_prompt(
    raw_text: str,
    known_parties: str = "",
    operation_name: str = "",
    date: str = "",
    session_history: str = "",
    user_context: str = "",
) -> str:
    ontology = _load_ontology()
    ontology_text = yaml.dump(ontology, allow_unicode=True, default_flow_style=False)

    return SYSTEM_PROMPT.format(
        known_parties=known_parties or "nicht angegeben",
        operation_name=operation_name or "nicht angegeben",
        date=date or "nicht angegeben",
        ontology_text=ontology_text,
        session_history=session_history or "keine vorherigen Funksprüche",
        user_context=user_context or "kein zusätzlicher Kontext",
        raw_text=raw_text,
    )


def _build_correction_prompt(
    raw_text: str,
    refined_text: str,
    corrections: str,
) -> str:
    ontology = _load_ontology()
    ontology_text = yaml.dump(ontology, allow_unicode=True, default_flow_style=False)

    return CORRECTION_PROMPT.format(
        corrections=corrections,
        ontology_text=ontology_text,
        raw_text=raw_text,
        refined_text=refined_text,
    )


def _call_llm(full_prompt: str) -> dict:
    url = _get_llm_url()
    model = _get_llm_model()
    max_retries = _get_max_retries()
    timeout = _get_timeout()

    payload = {
        "model": model,
        "prompt": full_prompt,
        "stream": False,
    }

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("LLM request attempt %d/%d to %s", attempt, max_retries, model)
            response = requests.post(url, json=payload, timeout=timeout)
            if response.status_code == 200:
                data = response.json()
                reply = data.get("response", "")
                logger.info("LLM raw response: %.120s", reply)
                return _parse_llm_json(reply)
            else:
                logger.warning("LLM returned status %d: %s", response.status_code, response.text)
        except requests.exceptions.RequestException as e:
            logger.warning("LLM attempt %d failed: %s", attempt, e)
            if attempt == max_retries:
                raise RuntimeError(f"LLM failed after {max_retries} attempts") from e
    raise RuntimeError(f"LLM failed after {max_retries} attempts")


def _parse_llm_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import re
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        logger.error("Failed to parse LLM JSON: %.200s", text)
        return {"refined_text": text, "sender": "", "receiver": "", "keywords": [], "notes": ""}


def refine_transcription(
    raw_text: str,
    known_parties: str = "",
    operation_name: str = "",
    date: str = "",
    session_history: str = "",
    user_context: str = "",
) -> dict:
    prompt = _build_prompt(
        raw_text=raw_text,
        known_parties=known_parties,
        operation_name=operation_name,
        date=date,
        session_history=session_history,
        user_context=user_context,
    )
    full_prompt = prompt + "\n\nZu verarbeitender Rohtext:\n" + raw_text
    return _call_llm(full_prompt)


def correct_transmission(
    raw_text: str,
    refined_text: str,
    corrections: str,
) -> dict:
    prompt = _build_correction_prompt(
        raw_text=raw_text,
        refined_text=refined_text,
        corrections=corrections,
    )
    return _call_llm(prompt)
