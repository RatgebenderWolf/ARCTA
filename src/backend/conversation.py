"""
ARCTA - Funkverkehr-Gruppierung
Fasst die einzeln veredelten Funksprüche zu Funkverkehren (Gesprächen) zusammen.

Ein Funkverkehr endet, wenn
  - der vorherige Funkspruch das Schlüsselwort ENDE enthält (FORCE_CLOSE), oder
  - die zeitliche Lücke zum nächsten Funkspruch größer als ``timeout_seconds`` ist.
"""
import logging
import re
from typing import List

logger = logging.getLogger("arcta.conversation")

_ENDE_RE = re.compile(r"\bENDE\b", re.IGNORECASE)


def _has_content(tx: dict) -> bool:
    """True, wenn der Funkspruch echten Transkriptionstext enthält (kein Squelch)."""
    return bool((tx.get("raw_text") or "").strip())


def ends_conversation(tx: dict) -> bool:
    """True, wenn dieser Funkspruch einen Funkverkehr formal abschließt (ENDE).

    Prüft context_tags und refined_text (falls bereits veredelt) sowie den
    rohen STT-Text — Letzteres, weil die Gruppierung im neuen Ablauf VOR der
    LLM-Veredelung läuft und nur raw_text vorliegt.
    """
    if not _has_content(tx):
        return False
    tags = [str(t).upper() for t in (tx.get("context_tags") or [])]
    if "ENDE" in tags:
        return True
    return bool(
        _ENDE_RE.search(tx.get("refined_text", "") or "")
        or _ENDE_RE.search(tx.get("raw_text", "") or "")
    )


def _start(tx: dict) -> float:
    return float((tx.get("timestamp_relative") or {}).get("start", 0.0))


def _end(tx: dict) -> float:
    return float((tx.get("timestamp_relative") or {}).get("end", 0.0))


def group_into_conversations(
    transmissions: List[dict],
    timeout_seconds: float = 45.0,
) -> List[List[dict]]:
    """Gruppiert eine chronologische Funkspruch-Liste in Funkverkehre.

    Gibt eine Liste von Gruppen zurück; jede Gruppe ist eine Liste von
    Funkspruch-Dicts in der ursprünglichen Reihenfolge.
    """
    if not transmissions:
        return []

    groups: List[List[dict]] = [[transmissions[0]]]
    for tx in transmissions[1:]:
        prev = groups[-1][-1]
        gap = _start(tx) - _end(prev)
        if ends_conversation(prev) or gap > timeout_seconds:
            groups.append([tx])
        else:
            groups[-1].append(tx)

    logger.info("Grouped %d transmissions into %d conversation(s).",
                len(transmissions), len(groups))
    return groups
