# Changelog

Alle nennenswerten Änderungen an **ARCTA** werden in dieser Datei dokumentiert.

Format orientiert sich an [Keep a Changelog](https://keepachangelog.com/de/1.1.0/),
die Versionierung folgt [Semantic Versioning](https://semver.org/lang/de/).

> **Pflege:** Vor jedem `git push` mit einer Änderung wird hier ein Eintrag ergänzt
> (nicht nur in der Commit-Message). Die Version in `src/version.py` (`APP_VERSION`)
> wird bei jedem Release-Bump mit der obersten Version dieser Datei synchron gehalten.
> Noch nicht veröffentlichte Änderungen sammeln sich unter **[Unreleased]**.

## [Unreleased]

## [0.3.4] - 2026-12-13

### Behoben
- **Ein Funkspruch wurde in mehrere zerlegt, Teile gingen verloren:** Die Silero-VAD
  schnitt schon bei 800 ms Sprechpause (`vad_silence_ms`) und verwarf Sprachinseln unter
  1500 ms als Squelch (`vad_min_speech_ms`). Beispiel LKW-Brand (dial): „Hier Florian
  Melk, verstanden, Abblasen am Tank, Sperrbereich dreihundert Meter, Räumung der ersten
  Häuser. Polizei und Rettungsdienst werden alarmiert — ende" wurde zu drei Funksprüchen
  (der mittlere mit falschem Sender), „Sperrbereich dreihundert Meter" (1,5 s) fehlte
  ganz. Messung über alle 84 Einzel-Funksprüche des Datensatzes: Pausen innerhalb eines
  Funkspruchs ≤ 1,5 s (p95 0,9 s), zwischen Funksprüchen ≥ 2,5 s. Neue Defaults
  **`vad_silence_ms: 1500`, `vad_min_speech_ms: 300`**: zerteilte Funksprüche 13/84 → 1/84,
  verworfene Sprache 8,6 s → 0 s (Mikrofon; SDR 13 → 0 bzw. 3,6 s → 0 s).
- **KI führt VAD-Bruchstücke zusammen:** Grenzprüfung und Veredelung sehen jetzt die
  Pause vor jedem Eintrag („Pause davor 0.8s"); neue Regel im Review-Prompt: kurze Pause
  ohne eigenen Rufaufbau = Fortsetzung desselben Sprechers → zusammenführen.
- **Ganzer Funkverkehr blieb unbearbeitet (UNBEKANNT, Rohtext):** Schrieb die KI
  ungültiges JSON (z. B. einen `//`-Kommentar mitten im Objekt), wurde der Verkehr sofort
  verworfen. `review_conversation()` versucht es jetzt ein zweites Mal mit dem Hinweis auf
  strikt gültiges JSON (`REVIEW_MAX_ATTEMPTS = 2`; gilt auch fürs Self-Healing).
- **Self-Healing korrigierte die Funksprüche nicht:** „Protokoll neu synchronisieren"
  schickte jeden Funkspruch einzeln an die KI (z. B. 43 Calls à ~30 s). Jede Interaktion
  brach den langen Lauf ab — im Beispiel `lkwbrand_gefahrgut_leiben_B_dial_mic` wurde nur
  der erste Funkspruch geprüft; die Parteien-Liste war schon gespeichert, im Protokoll
  blieben „Florian Mank"/„Mück". Zudem erfuhr die KI nie, welche Namen der Benutzer als
  falsch entfernt hatte.

### Geändert
- **Self-Healing gesamthaft je Funkverkehr:** Alle Funkverkehre werden erneut mit
  `review_conversation()` geprüft (ein Call je Verkehr, mit Kontext des ganzen
  Gesprächs). Die Korrekturen des Benutzers gehen als verbindlicher Block in den Prompt
  (`llm_client.build_healing_corrections()`): Einsatzbezeichnung, Datum, gültige
  Parteien und **aus der Liste entfernte Namen als Fehlerkennungen**, je mit der
  vermutlich gemeinten Partei (`views.removed_party_names()`, z. B.
  „Florian Mank" → „Florian Melk"). Sammelrufe („Alle") zählen nicht als Fehlerkennung.
- „Protokoll neu synchronisieren" ist immer aktiv (auch ohne neue Änderung, z. B. um
  ein Protokoll erneut prüfen zu lassen).
- Nach dem Self-Healing meldet die App, wie viele Verkehre geprüft wurden, und warnt,
  falls als falsch markierte Namen noch im Protokoll stehen (`views.leftover_names()`).

### Hinzugefügt
- **Fortschrittsanzeige beim Self-Healing:** Ladebalken (Funkverkehr x/y, Prozent,
  Laufzeit), Status-Log je Verkehr und Hinweis, während des Laufs nicht zu klicken.
- **Unterbrochenes Self-Healing fortsetzen:** Der Stand wird nach jedem Verkehr
  gespeichert (`healing_pending`, auch über Refresh). Phase 2 zeigt dann
  „▶️ Self-Healing fortsetzen" bzw. „Abbrechen (Zwischenstand behalten)".
- **Funkspruch-Tabelle (Phase 2/3) mit Zeilenumbruch:** Lange Funksprüche werden
  umgebrochen statt abgeschnitten (Zeilenhöhe passend zum längsten Spruch,
  `components.table_row_height()`; das Datagrid bricht erst ab > 64 px um). Die Tabelle
  bleibt ein scrollbarer Ausschnitt (max. 520 px), Spaltenbreiten sind per Maus änderbar.
  Spalte „Quelldatei" entfernt — unter der Tabelle steht stattdessen, welche Nummern zu
  welcher Audiodatei gehören (z. B. „Nr. 1–7: a.wav · Nr. 8–15: b.wav",
  `components.source_file_ranges()`).
  Der Vergrößern-Griff unten rechts ist gesperrt (per CSS im Container `tx_table`),
  weil die Tabelle sich sonst über nachfolgende Elemente ziehen ließ.
- **🏠 Startseite** in der Sidebar: zurück zum Upload (auch von der Seite
  „LLM-Protokoll"); ein offenes Projekt wird geschlossen und bleibt gespeichert.

## [0.3.3] - 2026-12-13

### Hinzugefügt
- **Fortschrittsanzeige in Phase 1:** Schrittleiste (✅ erledigt / ⏳ aktiv / ⬜ offen)
  über „Audio & Transkription → Funkverkehr-Grenzen → Veredelung (LLM) →
  Einsatzbezeichnung" plus Ladebalken über die gesamte Pipeline mit Prozent, aktuellem
  Schritt (Datei/Segment bzw. Funkverkehr x/y) und verstrichener Zeit. Bisher lief der
  Balken nur während der STT-Phase. Neues Modul `frontend/progress.py`.
- **Einsatzbezeichnung als überschreibbarer KI-Vorschlag:** Der Vorschlag wird zusätzlich
  unverändert in `session_metadata["operation_name_suggestion"]` gespeichert. Wird das
  Feld überschrieben, zeigt das Formular den KI-Vorschlag weiter an und bietet
  „↩️ Vorschlag übernehmen" zum Wiederherstellen.
- **PDF-Protokoll: Funkverkehre getrennt:** Zwischen zwei Funkverkehren (`session_id`)
  steht in der Funkspruch-Tabelle eine Leerzeile (`exporter.conversation_blocks()`).

### Behoben
- **Einsatzbezeichnung blieb leer:** Der Vorschlags-Call hatte nur 256 Tokens Budget;
  Reasoning-Modelle (z. B. `deepseek/deepseek-v4-flash`) verbrauchten es vollständig
  fürs „Denken" und lieferten keinen Inhalt (`finish_reason: length`). Jetzt gilt das
  normale Budget (`review_max_tokens` bzw. `max_tokens`).

## [0.3.2] - 2026-12-12

### Hinzugefügt
- **Seite „🧾 LLM-Protokoll" in der Weboberfläche:** Die App hat jetzt eine
  Seitennavigation (Sidebar: „Verarbeitung" / „LLM-Protokoll", URL `/llm-protokoll`).
  Die neue Seite zeigt `work/llm_trace.log` übersichtlich an: Kennzahlen (Anzahl Calls,
  Fehlschläge, Gesamtdauer, Kosten), Übersichtstabelle je Pipeline-Schritt (Calls,
  Fehler, Dauer, Prompt-/Output-Tokens) und je Request einen aufklappbaren Eintrag mit
  Tabs für LLM-Output (JSON formatiert), Prompt (inkl. Cache-Prefix-Teil), Parameter
  und Response-Body. Filter nach Pipeline-Schritt und „Nur Fehler"; fehlgeschlagene
  Calls sind rot markiert und aufgeklappt; Download der Rohdatei.
- `llm_client.parse_llm_trace()` / `read_llm_trace()`: Parser für das Protokollformat
  (Gegenstück zu `_write_trace()`).
- **Gespeicherte Projekte:** Nach der Verarbeitung wird der Bearbeitungsstand als
  Projekt in `work/projects/<id>.json` gespeichert (neues Modul `backend/project_store.py`,
  Anbindung `frontend/project_state.py`) und bei jeder Änderung automatisch
  aktualisiert — inkl. noch nicht synchronisierter Formularwerte. Die Projekt-ID steht in
  der URL (`?projekt=<id>`): Ein Browser-Refresh (F5) oder App-Neustart stellt Phase,
  Funksprüche und Metadaten wieder her. Auf der Upload-Seite listet „📁 Gespeicherte
  Projekte" alle Projekte zum Fortsetzen oder Löschen.
- **Projekt-Block in der Sidebar:** „Projekt schließen" (zurück zum Upload, bleibt
  gespeichert) und „🗑️ Projekt beenden" (mit Bestätigung; löscht Projekt,
  LLM-Protokoll und temporäres Audio).
- **Phase 3 → Phase 2:** Button „⬅️ Zurück zur Validierung" im Export, um nachträglich
  Metadaten zu ändern oder neu zu synchronisieren.

### Geändert
- `main.py` nutzt `st.navigation`; die bisherige Oberfläche läuft als Seite
  „Verarbeitung", Sidebar-Einstellungen und Fehler-Log bleiben auf beiden Seiten sichtbar.
- **„Neue Sitzung starten" ersetzt durch „Projekt beenden":** Ein Projekt (und damit
  der Bearbeitungsstand) wird erst beim ausdrücklichen Beenden gelöscht; die
  Sidebar-Einstellungen (Modus/Modell) bleiben dabei erhalten.
- **PDF-Protokoll neu gestaltet:** Die Funksprüche stehen jetzt in einer Tabelle mit den
  Spalten Zeit, Empfänger, Sender und Funkspruch (korrigierter Text). Die Kopfzeile wird
  auf Folgeseiten wiederholt; Zeitstempel bei MAYDAY/FLASH/SEHR_DRINGEND bleiben farbig.
  Bei den Einsatzdaten gibt es neu die **Einsatzdauer** (`HH:MM:SS`, erster bis letzter
  Funkspruch). Die beteiligten Einheiten stehen untereinander und alphabetisch sortiert.
- **PDF-Fußzeile mit ARCTA-Version:** „Erstellt am TT.MM.JJJJ HH:MM mit ARCTA 0.3.2".
- `APP_VERSION` liegt jetzt in `src/version.py` (einzige Quelle für Sidebar und PDF);
  ein Test prüft den Abgleich mit der obersten CHANGELOG-Version.
- Veraltetes `use_container_width` durch `width="stretch"` ersetzt (Streamlit-Deprecation).
- **Tabelle „Erkannte Funksprüche":** Die Spalten „Priorität" und „Tags" werden nicht
  mehr angezeigt. Die Werte (`priority`, `context_tags`) bleiben im Datensatz und im
  JSON-Export erhalten.

### Behoben
- **Mehrfach-Empfänger erzeugten Sammeleinträge bei den Parteien:** Werden mit einem
  Funkspruch mehrere Parteien gleichzeitig gerufen („Lastrohr, Pumpe Rohr und Tankrohr
  von Einsatzleitung, kommen"), bleibt der Empfänger im Funkspruch, in der Tabelle und im
  PDF vollständig stehen. In der Liste der beteiligten Parteien erscheinen jetzt aber
  die einzelnen Parteien statt eines Eintrags „Lastrohr, Pumpe Rohr und Tankrohr"
  (neues Modul `backend/parties.py`: Trennung an Komma, Semikolon, „und", „sowie", „&").
  Gilt für die initiale Parteien-Liste, den Abgleich nach dem Self-Healing, das
  manuelle Hinzufügen („A und B" → zwei Einträge) und das PDF. Der Review-Prompt
  bittet das LLM zusätzlich, bei Sammelrufen alle Empfänger kommagetrennt anzugeben.
- **Beteiligte Parteien nach „Protokoll neu synchronisieren":** Schreibt die KI einen vom
  Benutzer eingegebenen Parteinamen beim Self-Healing anders (z. B. „Lotze" → „Lotse"),
  stand im Protokoll unter „Beteiligte Einheiten" noch die Eingabe des Benutzers, in den
  Funksprüchen aber die KI-Schreibweise. Die Parteien-Liste wird nach dem Self-Healing
  jetzt per Ähnlichkeitsabgleich (`views.reconcile_parties()`) auf die Schreibweise der
  Sender/Empfänger angeglichen; Parteien ohne passenden Sender/Empfänger bleiben unverändert.

## [0.3.1] - 2026-12-07

### Hinzugefügt
- **README – Abschnitt „Verwendete Drittsoftware (Danksagung)":** vollständige Auflistung
  aller Python-Bibliotheken (Streamlit, Requests, pydub, PyYAML, silero-vad, NumPy, SciPy,
  ReportLab, python-dotenv, PySoundFile, PyTorch), Test-Abhängigkeiten sowie externer Tools
  und Dienste (FFmpeg, libsndfile, Whisper, Ollama, OpenRouter) mit jeweiliger Lizenz.
- **README – Haftungsausschluss:** KI-Ausgaben sind fehleranfällig und **nicht
  rechtsverbindlich**; manuelle fachliche Freigabe erforderlich; Bereitstellung „AS IS"
  ohne Gewährleistung; DSGVO-Verantwortung beim Betreiber.
- **README – Abschnitt „Lizenz & Nutzungsrechte":** „© 2026 Ralf Hörhager. Alle Rechte
  vorbehalten." Repository ist **source-available** (nur Ansicht), **kein** Open Source;
  keine Nutzungs-/Kopier-/Änderungsrechte ohne schriftliche Zustimmung. Hinweis auf das
  GitHub-seitige Fork-Recht bei öffentlichen Repos.

## [0.3.0] - 2026-10-29

### Hinzugefügt
- **LLM-Protokoll `work/llm_trace.log`:** Jeder LLM-Request wird mit vollständigem
  Prompt, Request-Parametern, LLM-Output und komplettem Response-Body lesbar
  protokolliert — inkl. Pipeline-Schritt (Grenzprüfung, Funkverkehr-Review,
  Einzel-Veredelung, JSON-Korrektur), Dauer und fehlgeschlagener Versuche
  (Timeout, HTTP-Fehler). Die Datei ist temporär: Sie wird beim Start jeder neuen
  Verarbeitung und beim Session-Reset gelöscht; der API-Key wird nicht protokolliert.
- **KI-Vorschlag für die Einsatzbezeichnung:** Nach der Funkverkehr-Veredelung schlägt
  das LLM (`llm_client.suggest_operation_name()`) aus dem veredelten Protokoll und dem
  User-Kontext eine Einsatzbezeichnung vor; sie ist in „Metadaten bearbeiten“
  vorbelegt und bleibt editierbar. Ohne erkennbare Einsatzart bleibt das Feld leer.

### Geändert
- **Beteiligte Parteien als bearbeitbare Liste:** Das Textfeld „Beteiligte Parteien
  (kommagetrennt)“ wurde durch eine Liste ersetzt — ➖ entfernt eine Partei, ➕ (oder
  Enter) fügt eine neue hinzu; Duplikate (ohne Groß-/Kleinschreibung) werden ignoriert.

## [0.2.1] - 2026-06-17

### Hinzugefügt
- `CHANGELOG.md` (diese Datei) als Release-Notes-Verlauf.
- `APP_VERSION`-Konstante in `src/main.py`; die Sidebar-Anzeige liest die Version
  von dort statt einer hartkodierten Zeichenkette.
- **Einstellungs-Panel in der Sidebar** (`render_settings_sidebar()`): Modus
  (local/online) je Service (STT/LLM) umschaltbar und Online-Modell aus einer fix
  definierten Liste wählbar. Die Auswahl gilt **nur für die laufende Sitzung**
  (session_state → Prozess-Override via `os.environ`), wird nicht gespeichert und
  fällt nach einem Neustart auf `config.yaml`/`.env` zurück.
- Modus-Overrides `STT_MODE` / `LLM_MODE` (Laufzeit/Sitzung) vor der Config in
  `stt_client._get_mode()` / `llm_client._get_mode()`.
- **Prompt-Caching für die Funkverkehr-Veredelung:** Der statische Prompt-Anfang
  (System + Ontologie + User-Kontext) wird in `review_conversation()` vom variablen
  Teil (Zeitbereich + Verkehr) getrennt und als eigener Content-Part mit
  `cache_control` an OpenRouter gesendet. Da dieser Prefix über alle Verkehre einer
  Session identisch ist, cachen ihn die Anbieter (Anthropic/Gemini explizit,
  OpenAI/DeepSeek automatisch) → günstigere und schnellere Folge-Calls. Cache-Treffer
  werden geloggt; im lokalen Modus (Ollama) wird der Prefix nur vorangestellt.

### Geändert
- Upload-Limit auf **1 GB** pro Datei angehoben (`--server.maxUploadSize 1024` in
  `run.sh` / `run.bat`; vorher Streamlit-Default 200 MB).
- `session_timeout_seconds` von 45 s auf **10 s** gesenkt (feinere Funkverkehr-Trennung).
- Squelch-Schwelle von `< 5` auf **`< 3`** Zeichen gesenkt, damit sehr kurze
  Funksprüche wie „Ende" nicht mehr als Rauschen verworfen werden.
- LLM `max_tokens` von 8192 auf **15000** erhöht (Ausgabe-Budget für lange Funkverkehre).

## [0.2.0] - 2026-06-17

### Geändert
- **Pipeline-Umbau (Performance):** Die LLM-Verarbeitung läuft nicht mehr pro
  VAD-Segment, sondern gesamthaft pro Funkverkehr. Statt N+M LLM-Calls fallen nur
  noch 1 Grenzprüfungs-Call + M Veredelungs-Calls an; die Ontologie wird je
  Verkehr statt je Segment übertragen. STT läuft zuerst über alle Segmente,
  das LLM erst am Ende gebündelt.

### Hinzugefügt
- **LLM-Grenzprüfung der Funkverkehre** (`segment_conversations()`): verifiziert
  die Trennung der Gespräche zusätzlich zur Heuristik (nicht mehr nur per
  STT-„ENDE"/Timeout); fällt bei ungültiger Partition auf die Heuristik zurück.
- `_get_review_max_tokens()` und durchgereichtes `max_tokens` für die
  Veredelungs-Calls (Default = konfiguriertes `max_tokens`).
- `ends_conversation()` prüft jetzt auch den Rohtext (`raw_text`), da die
  Gruppierung vor der LLM-Veredelung läuft.

### Behoben
- `.env`-Modell-Overrides wirken jetzt (`load_dotenv(..., override=True)`); die
  Sidebar zeigt das effektive Modell statt des Config-Defaults.
- OpenRouter-Provider-Fehler, die als HTTP 200 mit Error-Body kommen, werden
  erkannt und in der UI gemeldet; tolerantere Review-Validierung verhindert
  stillen Roh-Fallback.

## [0.1.0] - 2026-06-13

### Hinzugefügt
- Lokale Streamlit-Pipeline: Audio-Vorverarbeitung (Mono, 16 kHz, Peak-Norm),
  Silero-VAD-Segmentierung, Whisper-STT, Ollama-LLM-Veredelung, JSON/PDF-Export.
- Heuristische Funkverkehr-Gruppierung (`group_into_conversations()`) und
  per-Verkehr-Review-Loop (`review_conversation()`).
- Optionaler **Online-Modus** je Service über OpenRouter (STT + LLM).
- Ontologie auf drei Dateien aufgeteilt (`regeln.yaml`, `funkbegriffe.yaml`,
  `lokal.yaml`); zur Laufzeit gemergt.
- **Evaluierungs-Export** pro Audiodatei (`text_raw` vs. `text`) inkl.
  Laufzeit-, Kosten- und Kontext-Metadaten.
- Dokumentation: `README.md`, `docs/architecture.md`, `docs/requirements.md`.

[Unreleased]: https://github.com/RatgebenderWolf/ARCTA/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/RatgebenderWolf/ARCTA/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/RatgebenderWolf/ARCTA/releases/tag/v0.2.0
[0.1.0]: https://github.com/RatgebenderWolf/ARCTA/releases/tag/v0.1.0
