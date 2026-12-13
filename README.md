# smallcap.multibagger.3y.ml-upstox

Plug-and-play 3-Year Nifty Smallcap 250 backtest & shadow engine with a **Walk-Forward ML Regime & Seasonality Overlay** (`Upstox V3` + `GitHub Actions` + `GitHub Pages`).

## Folder Structure
- `.github/workflows/upstox_3y_ml_engine.yml` — GitHub Actions workflow runner
- `data/universes/` — Quarterly CSV files (`smallcap_250_YYYYQn.csv`)
- `data/active_universe.csv` — Active CSV uploaded from `docs/index.html`
- `docs/index.html` & `docs/ledger.html` — GitHub Pages trigger UI & ML vs. Baseline ledger dashboard
- `upstox_3y_ml_engine.py` — Data ingestion, walk-forward ML regime overlay, and simulation engine
- `upstox_ml_ledger.json` & `upstox_baseline_ledger.json` — Output ledgers
- `upstox_reports/` — Exported CSV reports

## Setup (3 Steps)
1. Enable **Settings → Actions → General → Workflow permissions → Read and write permissions**.
2. Enable **Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/docs`**.
3. Open your GitHub Pages URL (`docs/index.html`), upload your new CSV, enter your GitHub Fine-Grained PAT (`Contents` & `Actions`: Read & write) and Upstox Access Token, and click **Upload New CSV & Trigger Workflow**.
