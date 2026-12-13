"""
ARCTA - Fortschrittsanzeige der Verarbeitung (Phase 1)

Schrittleiste (✅ erledigt / ⏳ aktiv / ⬜ offen) + Ladebalken über die gesamte
Pipeline. Die Gewichtung der Schritte ist eine Schätzung des Zeitanteils; die
Berechnung (``overall_fraction``) ist rein und unabhängig von Streamlit testbar.
"""
import time

import streamlit as st

# (Schlüssel, Anzeigename, Anteil am Gesamtbalken) — Summe der Anteile = 1.0
STAGES = [
    ("stt", "Audio & Transkription", 0.45),
    ("segment", "Funkverkehr-Grenzen", 0.10),
    ("review", "Veredelung (LLM)", 0.40),
    ("name", "Einsatzbezeichnung", 0.05),
]
# Self-Healing („Protokoll neu synchronisieren"): ein Schritt, Fortschritt je Funkverkehr
HEALING_STAGES = [
    ("heal", "Self-Healing", 1.0),
]


def _stage_start(stage: str, stages=STAGES) -> float:
    start = 0.0
    for key, _, weight in stages:
        if key == stage:
            return start
        start += weight
    raise KeyError(stage)


def _stage_weight(stage: str, stages=STAGES) -> float:
    return next(w for k, _, w in stages if k == stage)


def overall_fraction(stage: str, part: float = 0.0, stages=STAGES) -> float:
    """Gesamtfortschritt 0..1, wenn ``stage`` zu ``part`` (0..1) erledigt ist."""
    part = min(max(float(part), 0.0), 1.0)
    return min(_stage_start(stage, stages) + _stage_weight(stage, stages) * part, 1.0)


def stt_part(file_index: int, total_files: int, done_chunks: int, n_chunks: int,
             prep_share: float = 0.1) -> float:
    """Anteil des STT-Schritts: jede Datei bekommt einen gleich großen Abschnitt,
    davon ``prep_share`` für Konvertierung/VAD, der Rest anteilig je Segment."""
    total_files = max(total_files, 1)
    within = prep_share
    if n_chunks > 0:
        within += (1.0 - prep_share) * min(done_chunks, n_chunks) / n_chunks
    elif done_chunks:  # Datei ohne Sprachsegmente ist nach der VAD fertig
        within = 1.0
    return (file_index + min(within, 1.0)) / total_files


def stage_line(current: str | None, stages=STAGES) -> str:
    """Markdown-Schrittleiste; ``current=None`` heißt: alles erledigt."""
    keys = [k for k, _, _ in stages]
    idx = len(keys) if current is None else keys.index(current)
    parts = []
    for i, (_, label, _) in enumerate(stages):
        if i < idx:
            parts.append(f"✅ {label}")
        elif i == idx:
            parts.append(f"⏳ **{label}**")
        else:
            parts.append(f"⬜ {label}")
    return " → ".join(parts)


def _fmt_elapsed(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


class PipelineProgress:
    """Rendert Schrittleiste + Ladebalken und aktualisiert sie in place."""

    def __init__(self, stages=STAGES, start_text: str = "Verarbeitung gestartet…"):
        self._stages = stages
        self._keys = [k for k, _, _ in stages]
        self._t0 = time.perf_counter()
        # Schrittleiste nur bei mehreren Schritten
        self._steps = st.empty() if len(stages) > 1 else None
        self._bar = st.progress(0.0, text=start_text)

    def update(self, stage: str, part: float, detail: str = ""):
        frac = overall_fraction(stage, part, self._stages)
        n = self._keys.index(stage) + 1
        label = self._stages[n - 1][1]
        text = (f"Schritt {n}/{len(self._stages)} · {label}" if self._steps is not None else label)
        if detail:
            text += f": {detail}"
        text += f" — {frac:.0%} · ⏱️ {_fmt_elapsed(time.perf_counter() - self._t0)}"
        if self._steps is not None:
            self._steps.markdown(stage_line(stage, self._stages))
        self._bar.progress(frac, text=text)

    def finish(self, text: str = "Verarbeitung abgeschlossen"):
        if self._steps is not None:
            self._steps.markdown(stage_line(None, self._stages))
        self._bar.progress(
            1.0, text=f"{text} — ⏱️ {_fmt_elapsed(time.perf_counter() - self._t0)}"
        )
