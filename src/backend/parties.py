"""
ARCTA - Beteiligte Parteien aus Sender/Empfänger ableiten.

Ein Funkspruch kann mehrere Parteien gleichzeitig ansprechen
(„Lastrohr, Pumpe Rohr und Tankrohr von Einsatzleitung, kommen"). Im Funkspruch bleibt
der Empfänger so stehen; für die Liste der beteiligten Parteien wird er in einzelne
Parteien zerlegt.
"""
import re
from typing import Iterable, List

UNKNOWN = "UNBEKANNT"

# Trenner zwischen mehreren Rufnamen: Komma, Semikolon, „und", „sowie", „&".
_SPLIT_RE = re.compile(r"\s*(?:,|;|&|\bund\b|\bsowie\b)\s*", re.IGNORECASE)


def split_parties(name: str) -> List[str]:
    """Zerlegt einen Sender/Empfänger in einzelne Parteien (ohne UNBEKANNT/Leeres)."""
    if not name:
        return []
    result = []
    for part in _SPLIT_RE.split(str(name)):
        part = " ".join(part.split())
        if part and part.upper() != UNKNOWN:
            result.append(part)
    return result


def unique_parties(names: Iterable[str]) -> List[str]:
    """Einzelparteien aus mehreren Namen, Reihenfolge erhalten, ohne Duplikate (case-insensitive)."""
    seen, result = set(), []
    for name in names:
        for party in split_parties(name):
            if party.casefold() not in seen:
                seen.add(party.casefold())
                result.append(party)
    return result


def parties_from_transmissions(transmissions: list) -> List[str]:
    """Alle Einzelparteien aus Sender/Empfänger der Funksprüche, in Reihenfolge des Auftretens."""
    names = []
    for tx in transmissions:
        ent = tx.get("entities") or {}
        names += [ent.get("sender") or "", ent.get("receiver") or ""]
    return unique_parties(names)
