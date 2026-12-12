"""
ARCTA - Seite „LLM-Protokoll": übersichtliche Anzeige von work/llm_trace.log.

Liest das Protokoll nur (keine State-Änderung an der Pipeline). Die Datei wird
weiterhin von ``llm_client`` geschrieben und bei Verarbeitungsstart/Reset gelöscht.
"""
import json
from typing import Any, Dict, Optional

import streamlit as st

from backend import llm_client


def _try_json(text: Optional[str]) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def extract_usage(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Token-/Kostenangaben aus dem Response-Body (OpenRouter: ``usage``, Ollama: ``*_count``)."""
    body = _try_json(entry.get("body"))
    if not isinstance(body, dict):
        return {}
    usage = body.get("usage")
    if isinstance(usage, dict):
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "cost": usage.get("cost"),
        }
    if "prompt_eval_count" in body or "eval_count" in body:
        return {
            "prompt_tokens": body.get("prompt_eval_count"),
            "completion_tokens": body.get("eval_count"),
        }
    return {}


def _fmt_tokens(usage: Dict[str, Any]) -> str:
    p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if p is None and c is None:
        return ""
    return f"{p or 0}→{c or 0} Tok."


def _render_entry(idx: int, entry: Dict[str, Any]):
    usage = extract_usage(entry)
    icon = "✅" if entry["ok"] else "❌"
    dur = f"{entry['duration']:.2f}s" if entry["duration"] is not None else "?"
    time_part = entry["timestamp"][-8:] if entry["timestamp"] else ""
    title_bits = [f"{icon} #{idx}", time_part, f"**{entry['step']}**",
                  entry["mode"], dur, _fmt_tokens(usage)]
    with st.expander(" · ".join(b for b in title_bits if b), expanded=not entry["ok"]):
        if not entry["ok"]:
            st.error(f"Status: {entry['status'] or 'unbekannt'}")
        cols = st.columns(4)
        cols[0].caption(f"Zeit: {entry['timestamp']}")
        cols[1].caption(f"Status: {entry['status']}")
        model = entry["params"].get("model") if isinstance(entry["params"], dict) else None
        cols[2].caption(f"Modell: {model or '–'}")
        if usage.get("cost") is not None:
            cols[3].caption(f"Kosten: ${usage['cost']:.5f}")
        elif usage.get("cached_tokens"):
            cols[3].caption(f"Cache-Treffer: {usage['cached_tokens']} Tok.")

        tab_out, tab_prompt, tab_params, tab_body = st.tabs(
            ["LLM-Output", f"Prompt ({len(entry['prompts'])})", "Parameter", "Response-Body"])
        with tab_out:
            parsed = _try_json(entry["output"])
            if parsed is not None:
                st.json(parsed)
            elif entry["output"]:
                st.code(entry["output"], language=None, wrap_lines=True)
            else:
                st.caption("Kein LLM-Output.")
        with tab_prompt:
            n = len(entry["prompts"])
            for i, part in enumerate(entry["prompts"], 1):
                if n > 1:
                    st.markdown(f"**Teil {i}/{n}**"
                                + (" — statischer Prefix (Prompt-Cache)" if i == 1 else ""))
                st.code(part, language=None, wrap_lines=True)
        with tab_params:
            if isinstance(entry["params"], dict):
                st.json(entry["params"])
            else:
                st.code(entry["params"] or "", language=None)
        with tab_body:
            body = _try_json(entry["body"])
            if body is not None:
                st.json(body, expanded=False)
            elif entry["body"]:
                st.code(entry["body"], language=None, wrap_lines=True)
            else:
                st.caption("Kein Response-Body.")


def render_llm_trace_page():
    """Eigene Seite: Übersicht + Details aller LLM-Calls der aktuellen Verarbeitung."""
    st.header("🧾 LLM-Protokoll")
    st.caption("Alle LLM-Requests der aktuellen Verarbeitung (Prompt, Parameter, Antwort). "
               "Das Protokoll wird beim Start einer neuen Verarbeitung und beim "
               "Beenden des Projekts gelöscht.")

    entries = llm_client.read_llm_trace()
    top = st.columns([1, 1, 4])
    top[0].button("🔄 Aktualisieren", key="trace_refresh")
    if llm_client.LLM_TRACE_PATH.exists():
        top[1].download_button(
            "⬇️ Rohdatei", data=llm_client.LLM_TRACE_PATH.read_bytes(),
            file_name="llm_trace.log", mime="text/plain", key="trace_download")

    if not entries:
        st.info("Noch keine LLM-Calls protokolliert. Starte eine Verarbeitung auf der Seite "
                "„Verarbeitung“.")
        return

    usages = [extract_usage(e) for e in entries]
    total_cost = sum(u.get("cost") or 0 for u in usages)
    m = st.columns(4)
    m[0].metric("LLM-Calls", len(entries))
    m[1].metric("Fehlgeschlagen", sum(1 for e in entries if not e["ok"]))
    m[2].metric("Gesamtdauer", f"{sum(e['duration'] or 0 for e in entries):.1f}s")
    m[3].metric("Kosten", f"${total_cost:.4f}" if any(u.get("cost") is not None for u in usages)
                else "–")

    # Kompakte Übersicht je Pipeline-Schritt
    steps: Dict[str, Dict[str, Any]] = {}
    for e, u in zip(entries, usages):
        s = steps.setdefault(e["step"], {"Schritt": e["step"], "Calls": 0, "Fehler": 0,
                                         "Dauer [s]": 0.0, "Prompt-Tok.": 0, "Output-Tok.": 0})
        s["Calls"] += 1
        s["Fehler"] += 0 if e["ok"] else 1
        s["Dauer [s]"] = round(s["Dauer [s]"] + (e["duration"] or 0), 2)
        s["Prompt-Tok."] += u.get("prompt_tokens") or 0
        s["Output-Tok."] += u.get("completion_tokens") or 0
    st.dataframe(list(steps.values()), hide_index=True, width="stretch")

    f = st.columns([3, 1])
    selected = f[0].multiselect("Pipeline-Schritt filtern", options=list(steps),
                                key="trace_filter_steps", placeholder="Alle Schritte")
    only_errors = f[1].toggle("Nur Fehler", key="trace_only_errors")

    st.divider()
    shown = 0
    for idx, e in enumerate(entries, 1):
        if selected and e["step"] not in selected:
            continue
        if only_errors and e["ok"]:
            continue
        _render_entry(idx, e)
        shown += 1
    if not shown:
        st.caption("Keine Einträge für diesen Filter.")
