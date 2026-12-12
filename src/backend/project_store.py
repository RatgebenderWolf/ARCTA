"""
ARCTA - Projekt-Speicher: persistiert den Bearbeitungsstand einer Sitzung auf Platte.

Ein „Projekt" entsteht nach erfolgreicher Verarbeitung und enthält alles, was für das
Weiterarbeiten nötig ist (Phase, Funksprüche, Metadaten, Formularwerte). Es liegt als
JSON in ``work/projects/<id>.json`` und überlebt so einen Browser-Refresh oder
App-Neustart. Gelöscht wird es erst, wenn der Benutzer das Projekt beendet.
"""
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("arcta.projects")

PROJECTS_DIR = Path(__file__).resolve().parent.parent.parent / "work" / "projects"

# IDs kommen u. a. aus der URL (?projekt=...) — nur hex zulassen (kein Path-Traversal).
_ID_RE = re.compile(r"^[0-9a-f]{8,64}$")


def is_valid_id(project_id: Any) -> bool:
    return isinstance(project_id, str) and bool(_ID_RE.match(project_id))


def _path(project_id: str) -> Path:
    if not is_valid_id(project_id):
        raise ValueError(f"Ungültige Projekt-ID: {project_id!r}")
    return PROJECTS_DIR / f"{project_id}.json"


def save_project(project_id: str, state: Dict[str, Any]) -> None:
    """Schreibt den Projektstand atomar (temp-Datei + rename)."""
    path = _path(project_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_project(project_id) or {}
    data = {
        "project_id": project_id,
        "created_at": existing.get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "state": state,
    }
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_project(project_id: str) -> Optional[Dict[str, Any]]:
    """Liefert ``{"project_id", "created_at", "updated_at", "state"}`` oder None."""
    try:
        with open(_path(project_id), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, ValueError):
        return None
    except OSError as e:
        logger.warning("Projekt %s nicht lesbar: %s", project_id, e)
        return None
    return data if isinstance(data, dict) and isinstance(data.get("state"), dict) else None


def delete_project(project_id: str) -> None:
    try:
        _path(project_id).unlink(missing_ok=True)
    except (OSError, ValueError) as e:
        logger.warning("Projekt %s konnte nicht gelöscht werden: %s", project_id, e)


def project_title(state: Dict[str, Any]) -> str:
    """Anzeigename: Einsatzbezeichnung, sonst Quelldatei(en)."""
    meta = state.get("session_metadata") or {}
    name = (meta.get("operation_name") or "").strip()
    if name:
        return name
    files = sorted({tx.get("source_file", "") for tx in state.get("transmissions_data") or []
                    if tx.get("source_file")})
    if files:
        return files[0] + (f" (+{len(files) - 1})" if len(files) > 1 else "")
    return "Unbenanntes Projekt"


def list_projects() -> List[Dict[str, Any]]:
    """Alle gespeicherten Projekte, zuletzt geändert zuerst (Kurzinfo je Projekt)."""
    if not PROJECTS_DIR.exists():
        return []
    result = []
    for path in PROJECTS_DIR.glob("*.json"):
        data = load_project(path.stem) if is_valid_id(path.stem) else None
        if not data:
            continue
        state = data["state"]
        result.append({
            "project_id": data.get("project_id", path.stem),
            "title": project_title(state),
            "pipeline_step": state.get("pipeline_step", ""),
            "date": (state.get("session_metadata") or {}).get("date", ""),
            "transmissions": len(state.get("transmissions_data") or []),
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
        })
    result.sort(key=lambda p: p["updated_at"], reverse=True)
    return result
