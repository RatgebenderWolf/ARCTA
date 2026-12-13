"""
ARCTA - LLM Client
REST-Schnittstelle zur LLM-Verfeinerung mit exaktem BOS-System-Prompt, JSON-Format-Enforcement,
defensiver JSON-Validierungs-Schleife (max. 2 Korrekturversuche) und Fallback-Mechanismus.

Modus konfigurierbar via config.yaml -> llm_service.mode:
  - "local":  Ollama-REST-Endpunkt (z.B. qwen3.5:9b)
  - "online": OpenRouter Chat-Completions (z.B. deepseek/deepseek-v4-flash)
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
# Ontologie ist auf mehrere Dateien aufgeteilt (regeln/funkbegriffe/lokal).
# Fallback auf die alte Einzeldatei, falls das Verzeichnis fehlt.
ONTOLOGY_DIR = Path(__file__).resolve().parent.parent.parent / "config" / "ontology"
LEGACY_ONTOLOGY_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "ontology.yaml"
# Temporäres Protokoll aller LLM-Requests/-Responses (wird bei jeder neuen
# Verarbeitung und beim Beenden eines Projekts gelöscht).
LLM_TRACE_PATH = Path(__file__).resolve().parent.parent.parent / "work" / "llm_trace.log"

# Akkumulator für die Kosten eines einzelnen refine_transcription()-Aufrufs.
# Wird pro Aufruf zurückgesetzt; sammelt die Kosten über Initial- und
# Korrektur-Requests (nur Online-Modus liefert Kostenangaben via OpenRouter).
_cost_state: Dict[str, Any] = {"usd": 0.0, "seen": False}


def _reset_cost_state() -> None:
    _cost_state["usd"] = 0.0
    _cost_state["seen"] = False


def _record_cost(value: Any) -> None:
    if value is None:
        return
    try:
        _cost_state["usd"] += float(value)
        _cost_state["seen"] = True
    except (TypeError, ValueError):
        pass

SYSTEM_PROMPT_TEMPLATE = """\
SYSTEM:
Du bist eine hochpräzise Analyse-Einheit für den österreichischen BOS-Sprechfunk (Feuerwehr, Rettung, Bundesheer). Deine Aufgabe ist es, einen fehlerhaften, dialektgeprägten STT-Rohtext in ein standardisiertes, strukturiertes JSON-Format zu transformieren.

STRIKTE REGELN:
1. KORREKTUR & VOLLSTÄNDIGKEIT: Transformiere Dialektausdrücke und akustische Fehler in fehlerfreies Hochdeutsch unter strikter Einhaltung der BOS-Funksyntax (z.B. "florian amstetten von tank leiben" -> "Florian Amstetten von Tank Leiben"). Behalte dabei den GESAMTEN inhaltlichen Gehalt des Rohtexts — kürze NICHT. Offensichtliche STT-Artefakte (unverständliche Silben, Fremdsprachen-Rauschen am Satzende) dürfen entfernt werden. Gib in clean_text AUSSCHLIESSLICH den fertig korrigierten Text aus — KEINE Korrektur-Markierungen, Klammern oder Hinweise auf das ursprüngliche Wort, und schreibe ein korrigiertes Wort NICHT doppelt. WICHTIG: Ist der Rohtext leer oder kürzer als 3 Wörter, setze clean_text auf einen leeren String und sender/receiver auf "UNBEKANNT" — erfinde NICHTS.
2. ONTOLOGIE NUR ALS KORREKTUR-REFERENZ: Die bereitgestellte ONTOLOGIE dient ausschließlich dazu, bereits im Rohtext vorhandene Wörter zu normalisieren (z.B. "florian" → "Florian", "tank" → "Tank"). Sie ist in Abschnitte gegliedert: 'regeln' (Funkregeln, Steuerwörter, Buchstabieralphabet), 'funkbegriffe' (überregionale Fahrzeug-/Funktions-Rufzeichen, Dialekt-Synonyme) und 'lokal' (ortsspezifische Eigennamen: Feuerwehren, Orte, Organisationen des Einsatzraums). Nutze 'lokal' zur korrekten Schreibweise von Ortsbezeichnungen in Funkrufzeichen (z.B. "tank leiding" → "Tank Leiben"). Behalte Funkrufzeichen als gesprochenen Namen ("Tank Leiben") — ersetze sie NICHT durch den Fahrzeugtyp. Erfinde KEINE Inhalte, Namen oder Rufzeichen, die nicht im Rohtext stehen — auch wenn die ONTOLOGIE passende Einträge enthält.
3. IDENTIFIKATION: Ermittle anhand des Rohtexts und Mustern wie "SENDER von EMPFÄNGER" oder "HIER SENDER" das sendende und empfangende Funkrufzeichen. Sind sie im Rohtext nicht erkennbar, setze "UNBEKANNT".
4. KLASSIFIKATION: Bestimme den Nachrichtentyp (message_type) und die Priorität (priority) anhand der Schlüsselwörter in der ONTOLOGIE.
5. SEGMENTIERUNG: Falls der Rohtext Funksprüche von verschiedenen Sendern enthält (Zwischenfunken), trenne diese strikt.
6. OUTPUT: Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt, das exakt dem vorgegebenen SCHEMA entspricht. Füge keinerlei Erklärungen, Einleitungen oder Markdown-Formatierungen außerhalb des JSON-Blocks hinzu.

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
  "clean_text": "Vollständiger, ins Hochdeutsche korrigierter Funkspruch ohne Markierungen",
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
    """Lädt die Ontologie.

    Bevorzugt das Verzeichnis ``config/ontology/`` und liefert ein nach
    Dateiname (Stem) gruppiertes Dict, z.B. ``{"regeln": {...},
    "funkbegriffe": {...}, "lokal": {...}}``. Existiert das Verzeichnis nicht
    oder ist leer, wird die alte Einzeldatei ``config/ontology.yaml`` (flaches
    Dict) als Fallback geladen.
    """
    if ONTOLOGY_DIR.is_dir():
        merged: dict = {}
        for path in sorted(ONTOLOGY_DIR.glob("*.yaml")):
            with open(path, "r", encoding="utf-8") as f:
                merged[path.stem] = yaml.safe_load(f) or {}
        if merged:
            return merged
    if LEGACY_ONTOLOGY_PATH.exists():
        with open(LEGACY_ONTOLOGY_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _get_keywords(ontology: dict) -> dict:
    """Holt die ``keywords`` aus der (gruppierten oder flachen) Ontologie."""
    if "keywords" in ontology:  # flaches Legacy-Format
        return ontology.get("keywords") or {}
    return (ontology.get("regeln") or {}).get("keywords", {}) or {}


def _get_llm_config() -> dict:
    return _load_config().get("llm_service", {})


def _get_mode() -> str:
    # LLM_MODE erlaubt einen Laufzeit-/Sitzungs-Override (Einstellungsseite) vor der Config.
    return str(os.getenv("LLM_MODE", _get_llm_config().get("mode", "local"))).lower()


def _get_llm_url() -> str:
    return os.getenv(
        "LLM_URL",
        _get_llm_config().get("endpoint", "http://localhost:11434/api/generate"),
    )


def _get_llm_model() -> str:
    return os.getenv(
        "LLM_MODEL",
        _get_llm_config().get("model_name", "qwen3.5:9b"),
    )


def _online_cfg() -> dict:
    return _get_llm_config().get("online", {}) or {}


def _get_online_endpoint() -> str:
    return _online_cfg().get("endpoint", "https://openrouter.ai/api/v1/chat/completions")


def _get_online_model() -> str:
    return os.getenv(
        "LLM_ONLINE_MODEL",
        _online_cfg().get("model", "deepseek/deepseek-v4-flash"),
    )


def _get_history_size() -> int:
    return int(_get_llm_config().get("context_window_history_size", 5))


def _get_review_max_tokens() -> int:
    """Token-Budget für die gesamthaften Funkverkehr-Calls (Grenzprüfung + Review).
    Der Output ist ein JSON-Array mehrerer Funksprüche; standardmäßig wird das
    allgemeine max_tokens-Budget verwendet, optional separat via review_max_tokens."""
    cfg = _get_llm_config()
    return int(cfg.get("review_max_tokens", cfg.get("max_tokens", 2048)))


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


def reset_llm_trace() -> None:
    """Löscht das LLM-Protokoll (Start einer neuen Verarbeitung / Projekt beenden)."""
    try:
        LLM_TRACE_PATH.unlink(missing_ok=True)
    except OSError as e:
        logger.warning("LLM trace reset failed: %s", e)


def _write_trace(label: str, url: str, prompt_parts: List[str], params: dict,
                 status: Any, body: Any, content: Optional[str], duration: float) -> None:
    """Hängt einen LLM-Call (gesendeter Prompt + Antwort) lesbar an work/llm_trace.log an."""
    sep = _TRACE_SEP
    lines = [
        sep,
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {label} | {url} | {duration:.2f}s",
        sep,
        "----- REQUEST: Parameter -----",
        json.dumps(params, ensure_ascii=False, indent=2),
    ]
    for i, part in enumerate(prompt_parts, 1):
        suffix = f" (Teil {i}/{len(prompt_parts)})" if len(prompt_parts) > 1 else ""
        lines += [f"----- REQUEST: Prompt{suffix} -----", part]
    lines.append(f"----- RESPONSE: Status {status} -----")
    if content is not None:
        lines += ["----- RESPONSE: LLM-Output -----", content]
    if body is not None:
        body_text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False, indent=2)
        lines += ["----- RESPONSE: Vollständiger Body -----", body_text]
    try:
        LLM_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LLM_TRACE_PATH, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n\n")
    except OSError as e:
        logger.warning("LLM trace write failed: %s", e)


_TRACE_SEP = "=" * 100
_TRACE_SECTION_RE = re.compile(r"^----- (REQUEST|RESPONSE): (.+?) -----$", re.MULTILINE)


def _parse_trace_header(header: str) -> dict:
    """Zerlegt ``<zeit> | <label> | <url> | <dauer>s`` (Label darf '|' enthalten)."""
    parts = header.split(" | ")
    entry = {"timestamp": "", "label": header.strip(), "url": "", "duration": None}
    if len(parts) >= 4:
        entry["timestamp"] = parts[0].strip()
        entry["label"] = " | ".join(parts[1:-2]).strip()
        entry["url"] = parts[-2].strip()
        try:
            entry["duration"] = float(parts[-1].strip().rstrip("s"))
        except ValueError:
            pass
    return entry


def parse_llm_trace(text: str) -> List[Dict[str, Any]]:
    """Zerlegt den Inhalt von work/llm_trace.log in strukturierte Einträge.

    Gegenstück zu ``_write_trace()``. Jeder Eintrag: ``timestamp``, ``label``,
    ``step`` (Label ohne Modus-Suffix), ``mode`` (local|online), ``url``,
    ``duration``, ``params`` (dict oder Rohtext), ``prompts`` (Liste),
    ``status`` (Text), ``ok`` (bool), ``output`` (str|None), ``body`` (str|None).
    """
    entries: List[Dict[str, Any]] = []
    lines = text.split("\n")
    # Header-Positionen: Zeile zwischen zwei Separator-Zeilen
    starts = [i for i in range(1, len(lines) - 1)
              if lines[i - 1] == _TRACE_SEP and lines[i + 1] == _TRACE_SEP]
    for n, i in enumerate(starts):
        end = starts[n + 1] - 1 if n + 1 < len(starts) else len(lines)
        entry = _parse_trace_header(lines[i])
        body_text = "\n".join(lines[i + 2:end])
        sections = list(_TRACE_SECTION_RE.finditer(body_text))
        prompts: List[str] = []
        params: Any = None
        status = ""
        output = body = None
        for k, m in enumerate(sections):
            stop = sections[k + 1].start() if k + 1 < len(sections) else len(body_text)
            content = body_text[m.end():stop].strip("\n")
            kind, name = m.group(1), m.group(2)
            if kind == "REQUEST" and name == "Parameter":
                try:
                    params = json.loads(content)
                except ValueError:
                    params = content
            elif kind == "REQUEST" and name.startswith("Prompt"):
                prompts.append(content)
            elif kind == "RESPONSE" and name.startswith("Status"):
                status = name[len("Status"):].strip()
            elif kind == "RESPONSE" and name == "LLM-Output":
                output = content
            elif kind == "RESPONSE" and name.startswith("Vollständiger Body"):
                body = content
        label = entry["label"]
        mm = re.match(r"^(.*?)\s*\((local|online)\)$", label)
        entry.update(
            step=mm.group(1) if mm else label,
            mode=mm.group(2) if mm else "",
            params=params,
            prompts=prompts,
            status=status,
            ok=status == "200",
            output=output,
            body=body,
        )
        entries.append(entry)
    return entries


def read_llm_trace() -> List[Dict[str, Any]]:
    """Liest und parst work/llm_trace.log; leere Liste, wenn (noch) nicht vorhanden."""
    try:
        return parse_llm_trace(LLM_TRACE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except OSError as e:
        logger.warning("LLM trace read failed: %s", e)
        return []


def _traced_post(label: str, url: str, prompt_parts: List[str], params: dict,
                 extract, **post_kwargs) -> Optional[str]:
    """Führt einen POST aus und protokolliert Request und Response (auch Fehler).

    ``extract(resp)`` liefert den LLM-Output-Text oder None (→ Retry) bzw. wirft.
    """
    t0 = time.time()
    resp = None
    content: Optional[str] = None
    error: Optional[str] = None
    try:
        resp = requests.post(url, **post_kwargs)
        content = extract(resp)
        return content
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        if resp is not None:
            try:
                body: Any = resp.json()
            except ValueError:
                body = resp.text
            status: Any = resp.status_code
        else:
            body, status = None, "kein HTTP-Response"
        if error:
            status = f"{status} — {error}"
        _write_trace(label, url, prompt_parts, params, status, body, content,
                     time.time() - t0)


def _retry_post(post_fn, label: str, max_retries: int = 3) -> str:
    """Generischer Retry-Loop fuer LLM-Calls (exponentieller Backoff)."""
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("%s attempt %d/%d", label, attempt, max_retries)
            text = post_fn()
            if text is not None:
                return text
        except requests.exceptions.RequestException as e:
            logger.warning("%s attempt %d failed: %s", label, attempt, e)
            if attempt == max_retries:
                raise RuntimeError(f"LLM failed after {max_retries} attempts") from e
        if attempt < max_retries:
            time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"LLM failed after {max_retries} attempts")


def _post_local(prompt: str, max_tokens: Optional[int] = None,
                cache_prefix: Optional[str] = None, label: str = "LLM") -> str:
    """Ollama-Pfad: native /api/generate, Payload mit format=json.

    ``cache_prefix`` (statischer Prompt-Anfang) wird hier nur vorangestellt — Ollama
    nutzt den KV-Cache identischer Prefixe serverseitig automatisch.
    """
    url = _get_llm_url()
    model = _get_llm_model()
    cfg = _get_llm_config()
    timeout = 300

    full_prompt = f"{cache_prefix}\n\n{prompt}" if cache_prefix else prompt
    payload = {
        "model": model,
        "prompt": full_prompt,
        "options": {
            "temperature": float(cfg.get("temperature", 0.0)),
            "num_predict": int(max_tokens or cfg.get("max_tokens", 1024)),
        },
        "stream": False,
        "format": "json",
    }

    def _extract(resp) -> Optional[str]:
        if resp.status_code == 200:
            return resp.json().get("response", "")
        logger.warning("LLM (local) status %d: %s", resp.status_code, resp.text[:200])
        return None

    params = {k: v for k, v in payload.items() if k != "prompt"}

    def _do() -> Optional[str]:
        return _traced_post(f"{label} (local)", url, [full_prompt], params, _extract,
                            json=payload, timeout=timeout)

    return _retry_post(_do, "LLM (local)")


def _post_openrouter(prompt: str, max_tokens: Optional[int] = None,
                     cache_prefix: Optional[str] = None, label: str = "LLM") -> str:
    """OpenRouter-Pfad: OpenAI-kompatibles /chat/completions mit response_format json_object.

    Ist ``cache_prefix`` gesetzt, wird der statische Prompt-Anfang (System+Ontologie)
    als eigener Content-Part mit ``cache_control`` markiert. Anbieter mit explizitem
    Caching (Anthropic/Gemini) cachen diesen Prefix; Anbieter mit automatischem Caching
    (OpenAI/DeepSeek) ignorieren das Feld und cachen den identischen Prefix ohnehin.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "LLM (online) error: OPENROUTER_API_KEY ist nicht in der .env gesetzt. "
            "Setze den Key oder schalte llm_service.mode auf 'local'."
        )

    url = _get_online_endpoint()
    model = _get_online_model()
    cfg = _get_llm_config()
    timeout = 300

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://arcta.local",
        "X-Title": "ARCTA",
    }
    if cache_prefix:
        content: Any = [
            {"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": prompt},
        ]
    else:
        content = prompt
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": float(cfg.get("temperature", 0.0)),
        "max_tokens": int(max_tokens or cfg.get("max_tokens", 1024)),
        "response_format": {"type": "json_object"},
        # OpenRouter liefert damit die Kosten im usage-Feld der Antwort.
        "usage": {"include": True},
    }

    def _extract(resp) -> Optional[str]:
        if resp.status_code == 200:
            data = resp.json()
            # OpenRouter liefert Provider-Fehler teils mit HTTP 200 im Body. Das ist
            # NICHT durch Retry/Korrektur behebbar -> klar melden statt verschlucken.
            if isinstance(data, dict) and data.get("error"):
                err = data["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                logger.warning("LLM (online) provider error (HTTP 200 body): %s", str(err)[:500])
                raise RuntimeError(f"LLM (online) Provider-Fehler: {msg}")
            usage = data.get("usage") or {}
            _record_cost(usage.get("cost"))
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if cached:
                logger.info("LLM (online) prompt cache hit: %s gecachte Tokens", cached)
            try:
                return data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                logger.warning("LLM (online) unexpected response shape: %s", str(data)[:500])
                return ""
        logger.warning("LLM (online) status %d: %s", resp.status_code, resp.text[:500])
        # 4xx (außer 429) sind nicht durch Retry zu beheben — sofort abbrechen mit Server-Antwort.
        if 400 <= resp.status_code < 500 and resp.status_code != 429:
            raise RuntimeError(
                f"LLM (online) HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return None

    params = {k: v for k, v in payload.items() if k != "messages"}
    prompt_parts = [cache_prefix, prompt] if cache_prefix else [prompt]

    def _do() -> Optional[str]:
        return _traced_post(f"{label} (online)", url, prompt_parts, params, _extract,
                            json=payload, headers=headers, timeout=timeout)

    return _retry_post(_do, "LLM (online)")


def _http_post(prompt: str, max_tokens: Optional[int] = None,
               cache_prefix: Optional[str] = None, label: str = "LLM") -> str:
    """Versendet Prompt an konfigurierten LLM-Backend (local|online).

    ``cache_prefix`` ist der statische, über mehrere Calls identische Prompt-Anfang
    (für Prompt-Caching); ``prompt`` der variable Rest. ``label`` benennt den
    Pipeline-Schritt im LLM-Protokoll (work/llm_trace.log).
    """
    if _get_mode() == "online":
        return _post_openrouter(prompt, max_tokens, cache_prefix, label)
    return _post_local(prompt, max_tokens, cache_prefix, label)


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
    response_text = _http_post(prompt, label="Einzel-Veredelung")
    parsed = _parse_llm_json(response_text)

    if parsed and _validate_schema(parsed):
        return parsed

    # Up to 2 correction attempts
    for attempt in range(1, 3):
        logger.warning("LLM JSON invalid (attempt %d), sending correction prompt.", attempt)
        correction_prompt = JSON_CORRECTION_PROMPT.format(previous_output=response_text[:500])
        try:
            response_text = _http_post(correction_prompt,
                                       label=f"JSON-Korrektur {attempt}/2")
        except RuntimeError:
            break
        parsed = _parse_llm_json(response_text)
        if parsed and _validate_schema(parsed):
            return parsed

    return _fallback_result(raw_text)


def split_by_keywords(text: str) -> List[str]:
    """Phase-2 regex segmentation: split on BOS end-indicators from ontology."""
    ontology = _load_ontology()
    end_keywords = sorted(_get_keywords(ontology).keys(), key=len, reverse=True)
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
    _reset_cost_state()
    result = _call_llm_with_validation(prompt, raw_text)
    if _get_mode() == "online":
        result["cost_usd"] = _cost_state["usd"] if _cost_state["seen"] else None
    else:
        result["cost_usd"] = 0.0  # lokaler Modus ist kostenfrei
    return result


def get_effective_model_name() -> str:
    if _get_mode() == "online":
        return _get_online_model()
    return _get_llm_model()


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


# ---------------------------------------------------------------------------
# Funkverkehr-Review (Gesamt-Feedback-Loop über ein abgeschlossenes Gespräch)
# ---------------------------------------------------------------------------

# Aufgeteilt in einen STATISCHEN Prefix (System+Ontologie+User-Kontext; über alle
# Funkverkehre einer Session identisch -> Prompt-Caching) und einen VARIABLEN Teil
# (Zeitbereich + konkreter Verkehr). Der Prefix muss am Anfang stehen und darf keine
# pro-Call wechselnden Werte enthalten, sonst greift der Cache nicht.
REVIEW_SYSTEM_PREFIX = """\
SYSTEM:
Du bist eine hochpräzise Analyse-Einheit für den österreichischen BOS-Sprechfunk (Feuerwehr, Rettung, Bundesheer). Dir liegt ein VOLLSTÄNDIGER, bereits abgeschlossener Funkverkehr (Gespräch) vor — alle Funksprüche in chronologischer Reihenfolge.

AUFGABE: Überprüfe den GESAMTEN Verkehr im Zusammenhang und korrigiere frühere Funksprüche rückwirkend, wenn sich aus dem späteren Verlauf neue Erkenntnisse ergeben (z.B. ein anfangs unbekannter Sender wird später namentlich genannt; ein Ortsname/Rufzeichen wird erst später eindeutig).

STRIKTE REGELN:
1. KONSISTENZ: Vereinheitliche Rufzeichen, Sender/Empfänger und Schreibweisen über den gesamten Verkehr. Werden mehrere Parteien gleichzeitig angerufen, nenne im receiver ALLE, durch Komma getrennt (z.B. "Lastrohr, Pumpe Rohr, Tankrohr"). Übertrage später eindeutig erkannte Namen rückwirkend auf frühere "UNBEKANNT"-Einträge — aber nur, wenn der Kontext es klar hergibt.
2. KORREKTUR: Dialekt/akustische Fehler -> fehlerfreies Hochdeutsch in BOS-Funksyntax. clean_text OHNE Korrektur-Markierungen und ohne Wort-Dopplungen. Funkrufzeichen als gesprochenen Namen behalten (nicht durch Fahrzeugtyp ersetzen).
3. SEGMENTIERUNG: Du DARFST Funksprüche teilen (wenn mehrere Sender/Durchsagen in einem Eintrag stecken) oder zusammenführen (wenn ein Funkspruch fälschlich getrennt wurde). Bewahre die chronologische Reihenfolge. Die Einträge stammen aus einer automatischen Sprechpausen-Erkennung: Ein Eintrag mit kurzer Pause davor (unter ca. 2 s) OHNE eigenen Rufaufbau ("X von Y", "Hier X") ist fast immer die FORTSETZUNG desselben Sprechers (Sprechpause mitten im Funkspruch) — dann mit dem vorherigen Eintrag ZUSAMMENFÜHREN, Sender/Empfänger bleiben die des vorherigen. Ein Sprecherwechsel (Antwort) folgt typischerweise erst nach einer längeren Pause und beginnt mit "Hier ..." bzw. einem Rufaufbau.
4. ZEITSTEMPEL: Gib für jeden resultierenden Funkspruch start_time und end_time (Sekunden als float) an, innerhalb des unten angegebenen VERKEHRS-ZEITBEREICHS. Beim Zusammenführen den Bereich umspannen, beim Teilen sinnvoll aufteilen.
5. NICHTS ERFINDEN: Keine Inhalte, Namen oder Rufzeichen erfinden, die der Verkehr nicht hergibt.
6. OUTPUT: Antworte AUSSCHLIESSLICH mit validem JSON dieser Form (keine Erklärungen, kein Markdown):
{{"transmissions": [{{"clean_text": "...", "sender": "...", "receiver": "...", "message_type": "Meldung|Befehl|Frage|Antwort|Notruf|Durchsage|Funkspruch", "priority": "NORMAL|SEHR_DRINGEND|FLASH|MAYDAY", "keywords": ["..."], "start_time": 0.0, "end_time": 0.0}}]}}

ONTOLOGIE (YAML):
{ontology_yaml}

MANUELLER USER-KONTEXT:
{user_context}{corrections_block}"""

# Nur beim Self-Healing: verbindliche Korrekturen des Benutzers (Teil des cachebaren
# Prefix — innerhalb eines Self-Healing-Laufs für alle Verkehre identisch).
CORRECTIONS_BLOCK_TEMPLATE = """

VERBINDLICHE KORREKTUREN DES BENUTZERS (haben Vorrang vor RAW und BISHER — wende sie im GESAMTEN Verkehr auf clean_text, sender und receiver an):
{corrections}"""

# Sammelrufe sind keine Partei-Fehlerkennung, auch wenn der Benutzer sie aus der Liste nimmt.
COLLECTIVE_CALLS = {"alle", "an alle"}


def build_healing_corrections(operation_name: str, parties: List[str], date: str,
                              removed: Dict[str, Optional[str]]) -> str:
    """Korrekturtext für das Self-Healing.

    ``removed``: Namen, die als Sender/Empfänger im Protokoll vorkommen, vom Benutzer aber
    aus der Parteien-Liste entfernt wurden (= Fehlerkennungen) → vermutlich gemeinte
    gültige Partei oder None.
    """
    lines = []
    if operation_name:
        lines.append(f"- Einsatzbezeichnung: {operation_name}")
    if date:
        lines.append(f"- Einsatzdatum: {date}")
    if parties:
        lines.append("- Gültige beteiligte Parteien (genau diese Schreibweise verwenden): "
                     + "; ".join(parties))
    if removed:
        lines.append("- Vom Benutzer als FALSCH ERKANNT markierte Namen. Sie dürfen weder in "
                     "clean_text noch in sender/receiver vorkommen. Ersetze sie durch die "
                     "gemeinte gültige Partei (bzw. bei Ortsnamen durch den richtigen Ort "
                     "aus Kontext/Ontologie):")
        for name, hint in removed.items():
            lines.append(f'  - "{name}"' + (f' → vermutlich "{hint}"' if hint else ""))
        lines.append("  Ein falscher Name kann auch ein zerrissener Teil EINES gültigen Namens sein "
                     '(z. B. "Florian" + "Mück" = "Florian Melk") — dann NICHT als weitere '
                     "Partei behandeln. Erfinde keine Empfänger.")
    lines.append('- Sammelrufe wie "Alle" bleiben erlaubt; bei einem Ruf an alle ist receiver "Alle".')
    return "\n".join(lines)


REVIEW_TASK_TEMPLATE = """\
VERKEHRS-ZEITBEREICH: {range_start}–{range_end}

FUNKVERKEHR (chronologisch):
{conversation}"""


def _pause_before(transmissions: List[dict], i: int) -> str:
    """Pause (Sekunden) zwischen Funkspruch i-1 und i als Prompt-Hinweis."""
    if i == 0:
        return ""
    prev = (transmissions[i - 1].get("timestamp_relative") or {}).get("end", 0.0)
    cur = (transmissions[i].get("timestamp_relative") or {}).get("start", 0.0)
    return f" (Pause davor {max(0.0, float(cur) - float(prev)):.1f}s)"


def _render_conversation(transmissions: List[dict]) -> str:
    lines = []
    for i, tx in enumerate(transmissions, 1):
        tr = tx.get("timestamp_relative") or {}
        ent = tx.get("entities") or {}
        lines.append(
            f"[{i}] {tr.get('start', 0.0)}-{tr.get('end', 0.0)}{_pause_before(transmissions, i - 1)} | "
            f"{ent.get('sender', 'UNBEKANNT')} -> {ent.get('receiver', 'UNBEKANNT')} | "
            f"RAW: \"{tx.get('raw_text', '')}\" | BISHER: \"{tx.get('refined_text', '')}\""
        )
    return "\n".join(lines)


def _review_cost() -> Optional[float]:
    if _get_mode() == "online":
        return _cost_state["usd"] if _cost_state["seen"] else None
    return 0.0


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_review_item(item: dict, time_range: tuple) -> dict:
    lo, hi = time_range
    start = min(max(_coerce_float(item.get("start_time"), lo), lo), hi)
    end = min(max(_coerce_float(item.get("end_time"), hi), lo), hi)
    if end < start:
        end = start
    return {
        "clean_text": (item.get("clean_text") or "").strip(),
        "sender": item.get("sender") or "UNBEKANNT",
        "receiver": item.get("receiver") or "UNBEKANNT",
        "message_type": item.get("message_type") or "Meldung",
        "priority": item.get("priority") or "NORMAL",
        "keywords": item.get("keywords") or [],
        "start_time": round(start, 3),
        "end_time": round(end, 3),
    }


def _valid_review_item(item: Any) -> bool:
    required = {"clean_text", "sender", "receiver", "message_type", "priority"}
    return isinstance(item, dict) and required.issubset(item.keys()) and bool((item.get("clean_text") or "").strip())


REVIEW_MAX_ATTEMPTS = 2
REVIEW_RETRY_HINT = (
    "\n\nHINWEIS: Deine vorige Antwort war kein gültiges JSON. Antworte jetzt "
    "AUSSCHLIESSLICH mit strikt gültigem JSON im geforderten Schema — keine Kommentare "
    "(// oder /* */), keine Erklärungen, kein Markdown."
)


def review_conversation(transmissions: List[dict], user_context: str = "",
                        corrections: str = "", label: str = "Funkverkehr-Review") -> dict:
    """Prüft einen vollständigen Funkverkehr gesamthaft erneut.

    ``corrections`` (Self-Healing): verbindliche Benutzer-Korrekturen, siehe
    ``build_healing_corrections()``.

    Rückgabe: ``{"transmissions": [...] | None, "cost_usd": float|None}``.
    Bei ungültiger/fehlender LLM-Antwort ist ``transmissions`` None — der Aufrufer
    behält dann die ursprünglichen Funksprüche.
    """
    content = [tx for tx in transmissions if (tx.get("raw_text") or "").strip()]
    if not content:
        return {"transmissions": None, "cost_usd": 0.0}

    ontology_yaml = yaml.dump(_load_ontology(), allow_unicode=True, default_flow_style=False)
    starts = [float((tx.get("timestamp_relative") or {}).get("start", 0.0)) for tx in content]
    ends = [float((tx.get("timestamp_relative") or {}).get("end", 0.0)) for tx in content]
    time_range = (min(starts), max(ends))

    # Statischer Prefix (cachebar) + variabler Teil (Zeitbereich/Verkehr).
    cache_prefix = REVIEW_SYSTEM_PREFIX.format(
        ontology_yaml=ontology_yaml,
        user_context=user_context or "Kein zusätzlicher Kontext.",
        corrections_block=(CORRECTIONS_BLOCK_TEMPLATE.format(corrections=corrections)
                           if corrections else ""),
    )
    task = REVIEW_TASK_TEMPLATE.format(
        conversation=_render_conversation(content),
        range_start=time_range[0],
        range_end=time_range[1],
    )

    _reset_cost_state()
    valid: list = []
    response_text = ""
    # Bis zu 2 Versuche: Modelle schreiben gelegentlich ungültiges JSON (z. B. „//“-
    # Kommentare) — dann fiele sonst der ganze Verkehr auf den Rohtext zurück.
    for attempt in range(1, REVIEW_MAX_ATTEMPTS + 1):
        prompt = task if attempt == 1 else task + REVIEW_RETRY_HINT
        try:
            response_text = _http_post(
                prompt, max_tokens=_get_review_max_tokens(), cache_prefix=cache_prefix,
                label=label if attempt == 1 else f"{label} ({attempt}. Versuch)")
        except RuntimeError as e:
            logger.warning("Conversation review failed (HTTP): %s", e)
            return {"transmissions": None, "cost_usd": _review_cost(), "error": str(e)}

        parsed = _parse_llm_json(response_text)
        items = parsed.get("transmissions") if isinstance(parsed, dict) else None
        # Tolerant: gültige Einträge behalten, fehlerhafte einzeln verwerfen. Nur wenn
        # KEIN Eintrag gültig ist, neuer Versuch bzw. Originale beibehalten.
        valid = [it for it in items if _valid_review_item(it)] if isinstance(items, list) else []
        if valid:
            break
        logger.warning("Conversation review attempt %d returned no valid JSON.", attempt)
    if not valid:
        logger.warning("Conversation review returned no valid items; keeping originals. Raw: %s",
                       (response_text or "")[:300])
        return {"transmissions": None, "cost_usd": _review_cost(),
                "error": "LLM lieferte kein gültiges JSON-Ergebnis"}

    cleaned = [_normalize_review_item(it, time_range) for it in valid]
    return {"transmissions": cleaned, "cost_usd": _review_cost()}


# ---------------------------------------------------------------------------
# Funkverkehr-Grenzprüfung (LLM verifiziert die Gruppierung der Rohsegmente)
# ---------------------------------------------------------------------------

CONVERSATION_SPLIT_PROMPT = """\
SYSTEM:
Du bist eine hochpräzise Analyse-Einheit für den österreichischen BOS-Sprechfunk (Feuerwehr, Rettung, Bundesheer). Dir liegt eine zeitlich geordnete Liste einzelner Funksprüche (rohes STT-Transkript) vor.

AUFGABE: Gruppiere die Funksprüche in zusammenhängende FUNKVERKEHRE (Gespräche). Verlasse dich NICHT allein auf das Schlüsselwort "ENDE" — berücksichtige Sender/Empfänger, Thema, Rufaufbau ("X von Y, kommen") und zeitlichen Abstand. Ein neuer Verkehr beginnt typischerweise mit einem neuen Rufaufbau oder einem klaren Themen-/Beteiligtenwechsel; ein Verkehr schließt oft mit "ENDE".

STRIKTE REGELN:
1. Jeder Funkspruch (per Nummer) gehört zu GENAU EINEM Verkehr.
2. Bewahre die chronologische Reihenfolge; ein Verkehr ist ein zusammenhängender Block aufeinanderfolgender Nummern.
3. Verwende ALLE Nummern von 1 bis {n}, lasse keine aus und erfinde keine.
4. Erfinde keine Inhalte; nutze ausschließlich die vorliegenden Funksprüche.
5. OUTPUT: Antworte AUSSCHLIESSLICH mit validem JSON dieser Form (keine Erklärungen, kein Markdown):
{{"conversations": [[1, 2, 3], [4, 5]]}}

MANUELLER USER-KONTEXT:
{user_context}

FUNKSPRÜCHE (chronologisch, [Nr] start-end | RAW):
{segments}"""


def _render_raw_segments(transmissions: List[dict]) -> str:
    lines = []
    for i, tx in enumerate(transmissions, 1):
        tr = tx.get("timestamp_relative") or {}
        lines.append(
            f"[{i}] {tr.get('start', 0.0)}-{tr.get('end', 0.0)}{_pause_before(transmissions, i - 1)} | "
            f"\"{tx.get('raw_text', '')}\""
        )
    return "\n".join(lines)


def _valid_partition(groups: Any, n: int) -> bool:
    """True, wenn ``groups`` eine vollständige Partition von 1..n ist
    (jede Nummer genau einmal, nichts Fremdes)."""
    if not isinstance(groups, list) or not groups:
        return False
    seen: List[int] = []
    for g in groups:
        if not isinstance(g, list) or not g:
            return False
        for idx in g:
            if not isinstance(idx, int):
                return False
            seen.append(idx)
    return sorted(seen) == list(range(1, n + 1))


def segment_conversations(transmissions: List[dict], user_context: str = "") -> dict:
    """Lässt das LLM die Gruppierung der Rohsegmente in Funkverkehre verifizieren.

    ``transmissions`` ist die chronologische Liste der Content-Funksprüche
    (ohne Squelch). Rückgabe:
    ``{"groups": [[tx, ...], ...] | None, "cost_usd": float|None}``.
    Bei ungültiger/fehlender LLM-Antwort ist ``groups`` None — der Aufrufer
    fällt dann auf die heuristische Gruppierung zurück.
    """
    content = [tx for tx in transmissions if (tx.get("raw_text") or "").strip()]
    if len(content) < 2:
        # Nichts zu trennen — alles ein Verkehr.
        return {"groups": [content] if content else None, "cost_usd": 0.0}

    prompt = CONVERSATION_SPLIT_PROMPT.format(
        n=len(content),
        user_context=user_context or "Kein zusätzlicher Kontext.",
        segments=_render_raw_segments(content),
    )

    _reset_cost_state()
    try:
        response_text = _http_post(prompt, max_tokens=_get_review_max_tokens(),
                                   label="Grenzprüfung")
    except RuntimeError as e:
        logger.warning("Conversation split failed (HTTP): %s", e)
        return {"groups": None, "cost_usd": _review_cost()}

    parsed = _parse_llm_json(response_text)
    raw_groups = parsed.get("conversations") if isinstance(parsed, dict) else None
    if not _valid_partition(raw_groups, len(content)):
        logger.warning("Conversation split returned invalid partition; falling back to heuristic.")
        return {"groups": None, "cost_usd": _review_cost()}

    # Indizes (1-basiert) zu Funkspruch-Gruppen auflösen; Gruppen chronologisch ordnen.
    groups = [
        [content[idx - 1] for idx in sorted(g)]
        for g in sorted(raw_groups, key=lambda g: min(g))
    ]
    return {"groups": groups, "cost_usd": _review_cost()}


# ---------------------------------------------------------------------------
# Einsatzbezeichnung (KI-Vorschlag für die Metadaten)
# ---------------------------------------------------------------------------

OPERATION_NAME_PROMPT = """\
SYSTEM:
Du bist eine hochpräzise Analyse-Einheit für den österreichischen BOS-Sprechfunk (Feuerwehr, Rettung, Bundesheer). Dir liegt das vollständige, bereits veredelte Funkprotokoll eines Einsatzes vor.

AUFGABE: Schlage eine kurze, sachliche EINSATZBEZEICHNUNG vor (max. 8 Wörter), wie sie im Kopf eines Einsatzprotokolls steht — Einsatzart und, falls im Funkverkehr genannt, Ort (z.B. "Brandeinsatz Wohnhaus Leiben", "Verkehrsunfall B3 Melk").

STRIKTE REGELN:
1. Nutze ausschließlich Informationen aus dem Funkprotokoll und dem User-Kontext — erfinde KEINE Orte, Namen oder Einsatzarten.
2. Ist die Einsatzart nicht erkennbar, setze operation_name auf einen leeren String.
3. OUTPUT: Antworte AUSSCHLIESSLICH mit validem JSON dieser Form (keine Erklärungen, kein Markdown):
{{"operation_name": "..."}}

MANUELLER USER-KONTEXT:
{user_context}

FUNKPROTOKOLL (chronologisch):
{protocol}"""


def suggest_operation_name(transmissions: List[dict], user_context: str = "") -> dict:
    """Lässt das LLM eine Einsatzbezeichnung aus dem veredelten Protokoll vorschlagen.

    Rückgabe: ``{"operation_name": str, "cost_usd": float|None}``; bei Fehler oder
    fehlendem Inhalt ist ``operation_name`` ein leerer String (Feld bleibt manuell).
    """
    lines = []
    for tx in transmissions:
        text = (tx.get("refined_text") or "").strip()
        if not text or not (tx.get("raw_text") or "").strip():
            continue
        ent = tx.get("entities") or {}
        lines.append(f"[{tx.get('timestamp_formatted', '')}] "
                     f"{ent.get('sender', 'UNBEKANNT')} -> {ent.get('receiver', 'UNBEKANNT')}: {text}")
    if not lines:
        return {"operation_name": "", "cost_usd": 0.0}

    prompt = OPERATION_NAME_PROMPT.format(
        user_context=user_context or "Kein zusätzlicher Kontext.",
        protocol="\n".join(lines),
    )

    _reset_cost_state()
    try:
        # Volles Budget (max_tokens aus der Config): Reasoning-Modelle verbrauchen
        # sonst das gesamte Budget mit „Denken" und liefern keinen Inhalt.
        response_text = _http_post(prompt, max_tokens=_get_review_max_tokens(),
                                   label="Einsatzbezeichnung")
    except RuntimeError as e:
        logger.warning("Operation name suggestion failed (HTTP): %s", e)
        return {"operation_name": "", "cost_usd": _review_cost()}

    parsed = _parse_llm_json(response_text)
    name = parsed.get("operation_name") if isinstance(parsed, dict) else None
    if not isinstance(name, str):
        logger.warning("Operation name suggestion returned no valid JSON: %s",
                       (response_text or "")[:200])
        return {"operation_name": "", "cost_usd": _review_cost()}
    return {"operation_name": " ".join(name.split()), "cost_usd": _review_cost()}
