# Drone Security Analyst Agent

A lightweight, cloud-ready prototype for autonomous perimeter drone security monitoring. It ingests paired drone telemetry and frame descriptions, tracks recurring entities across frames, evaluates deterministic security rules and optional Gemini reasoning, indexes every frame in **SQLite (FTS5) + FAISS**, and presents live operations in a **Streamlit** dashboard.

---

## Architecture

```mermaid
flowchart LR
    Feed["Paired Telemetry & Frame Stream"] --> Parser["Entity Parser & Normalizer"]
    Parser --> Memory["Cross-Frame Memory Tracker"]
    Memory --> Rules["Rule & Gemini Alert Engine"]
    Memory --> Indexer["FAISS + FTS5 Frame Indexer"]
    Rules --> SQLite["SQLite Store (frames, sightings, alerts)"]
    Indexer --> SQLite
    Indexer --> FAISS["FAISS IndexFlatIP"]
    SQLite --> RAG["Hybrid RRF Retriever & Q&A"]
    FAISS --> RAG
    SQLite --> UI["Streamlit Operations Dashboard"]
    RAG --> UI
```

### Core Components
- **Paired Data Pipeline (`data/sample_feed.json`, `src/models.py`, `src/frame_renderer.py`):** Processes 18 multi-scenario 24-hour patrol events (dawn sweep, daytime FedEx/DHL deliveries, `Blue Ford F150` dual visits, speeding vehicle, post-midnight gate loitering, low-battery return) plus live custom event injection and Pillow HUD rendering.
- **Cross-Frame Memory (`src/agent.py`):** Normalizes entities into canonical keys (`vehicle:blue_ford_f150`, `person:person_in_dark_hoodie`), detects repeat vehicle entries across the day, and accumulates zone dwell time (`dwell_seconds`).
- **Rule-Based & Gemini Alert Engine (`src/agent.py`, `src/config.py`):** Fires cooldown-deduplicated alerts for `MIDNIGHT_LOITERING` (`00:00`–`05:00`), `UNAUTHORIZED_SPEED_OR_ENTRY`, `REPEAT_VEHICLE_ENTRY`, and `DRONE_TELEMETRY_WARNING`. Uses `google-genai` (`gemini-2.5-flash`) when an API key is configured and falls back deterministically when offline or rate-limited.
- **Frame-by-Frame Indexing (`src/database.py`, `src/indexer.py`):** Stores structured logs, entity sightings, and alerts in SQLite (`FTS5` BM25) paired with a 512-dim `HashingVectorizer` + security-synonym `FAISS IndexFlatIP` index (zero PyTorch/GPU dependencies, < 1 GB RAM).
- **Dashboard UI (`app.py`):** Step-by-step and Auto-Play simulation playback, live custom event injector, security alerts banner & feed, one-sentence AI video summary card, natural-language Q&A (`Ask the Drone Agent`), filterable event logs with CSV export, and entity tracker.

---

## Project Structure

```text
├── app.py                              # Streamlit dashboard entry point
├── requirements.txt                    # Pinned lightweight dependencies
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml                     # Dark security theme & headless server config
│   └── secrets.toml.example            # Example secrets template (never commit real keys)
├── data/
│   └── sample_feed.json                # 18-event 24-hour multi-scenario patrol dataset
├── src/
│   ├── agent.py                        # Orchestrator, cross-frame memory, rules, Gemini/fallback
│   ├── config.py                       # Security thresholds & environment config
│   ├── database.py                     # Thread-safe SQLite + FTS5 persistence
│   ├── frame_renderer.py               # Lightweight Pillow HUD frame renderer
│   ├── indexer.py                      # FAISS IndexFlatIP + FTS5 hybrid RRF retrieval
│   └── models.py                       # Pydantic v2 schemas
└── tests/
    └── test_agent.py                   # Automated pytest verification suite
```

---

## Local Setup & Testing

```bash
# 1. Create and activate a virtual environment (Python 3.11+ recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated tests
pytest -v

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

### Optional Gemini API Key Configuration
The app runs out-of-the-box in **Deterministic Rule & Retrieval Mode** with zero API keys. To enable Gemini contextual reasoning, Q&A synthesis, and video summaries, set `GEMINI_API_KEY` using any of these methods (checked in priority order):
1. **Streamlit Secrets (Recommended for Cloud):** Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set `GEMINI_API_KEY = "..."`.
2. **Environment Variable / `.env`:** Export `GEMINI_API_KEY=...` (or `GOOGLE_API_KEY=...`).
3. **Runtime UI Sidebar:** Paste a key into **Optional Gemini API Key** for the current session.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (e.g. `https://github.com/Keerthi06-X/drone-security-analyst`).
2. Open [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your repository, branch (`main`), and main file path (`app.py`).
4. *(Optional)* Under **Advanced settings → Secrets**, paste:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ```
5. Click **Deploy**. Each visitor session uses an isolated temporary SQLite database and in-memory FAISS index with no GPU requirements.

---

## Sample Natural-Language Queries

Once frames are ingested (via **Step +1 Frame** or **Run Full 24h Feed**), try asking **Ask the Drone Agent**:
- `show all truck events` — Retrieves `Blue Ford F150` pickup truck visits, `White FedEx Delivery Truck`, and `Yellow DHL Courier Van` via FAISS synonym + FTS5 hybrid search.
- `Blue Ford F150 repeat entries` — Surfaces cross-frame memory confirming 2 distinct entries (`08:15` and `14:35`) and 4 total sightings.
- `main gate activity after midnight` — Returns `F-015`, `F-016`, and `F-017` (`00:01`–`00:03`) detailing the `MIDNIGHT_LOITERING` incident.
- `speeding vehicle` — Retrieves `F-011` (`Black Dodge Charger` clocked at `46 km/h`).
