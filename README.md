# NFL Matchup, Travel & Intelligence Hub

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + Folium + scikit-learn** sports analytics and forecasting dashboard analyzing all 32 NFL franchises across weekly matchups, travel distance and rest differentials, EPA-based offensive/defensive efficiency, against-the-spread (ATS) model audits, and fantasy football roster intelligence.

### Key Capabilities

- **Interactive NFL Matchup & Travel Map:** Explores stadium locations, travel arcs, weather conditions, and matchup win-probability forecasts via Folium with keyboard-accessible controls and screen-reader-friendly summaries.
- **Machine-Learning Win Probability & Margin Forecasting:** Trains time-series cross-validated `LogisticRegressionCV` and `RidgeCV` pipelines in [`update_model.py`](update_model.py) on multi-season `nflverse` play-by-play and schedule data to produce weekly predictions, team power rankings, model calibration metrics, and feature weights.
- **Weekly Slate Board & ATS Audit:** Filters weekly matchups by minimum model edge and grades historical predictions against closing spreads with tier-level and weekly ATS trend diagnostics.
- **Fantasy Roster Intelligence:** Supports demo leagues, manual roster building, bulk player import, and optional live Sleeper and Yahoo Fantasy league synchronization across customizable PPR scoring formats and bye-week alerts.
- **Accessible Visualizations & Exports:** Provides companion tables, accessible color palettes, and CSV/JSON exports for weekly slates, adjusted rankings, and scenario snapshots.

## Live Demo

> **Status:** `live` (see [`portfolio-metadata.json`](portfolio-metadata.json)). Launch the live application on [Streamlit Community Cloud](https://nfl-success-map-6jraysbtpjlwzniacjks39.streamlit.app/).
>
> Repository metadata (`description`, `topics`, and `homepage_url`) is synced automatically to GitHub on pushes to `main` touching [`portfolio-metadata.json`](portfolio-metadata.json), [`.github/workflows/sync-metadata.yml`](.github/workflows/sync-metadata.yml), or [`scripts/sync_github_metadata.py`](scripts/sync_github_metadata.py) using a short-lived GitHub App token (`vars.METADATA_SYNC_APP_ID` / `secrets.METADATA_SYNC_APP_PRIVATE_KEY` or `vars.DATA_REFRESH_APP_ID` / `secrets.DATA_REFRESH_APP_PRIVATE_KEY` with `Administration: write`, optional fallback `secrets.METADATA_SYNC_TOKEN`, or `--dry-run` with a warning annotation on `push` if credentials are not configured), and can also be triggered manually via `workflow_dispatch` or verified locally with `python scripts/sync_github_metadata.py --dry-run` (or `--check-homepage`).

## Repository Contents

| Path | Description |
| :--- | :--- |
| [`app.py`](app.py) | Main Streamlit application, interactive Folium map, weekly slate explorer, ATS audit views, and fantasy roster hub. |
| [`update_model.py`](update_model.py) | Automated ETL and `scikit-learn` training pipeline ingesting `nflverse` schedules and play-by-play data to regenerate weekly CSV outputs and `data_manifest.json`. |
| [`slate_board.py`](slate_board.py) | Weekly slate dataframe builder, edge-threshold filtering, and summary calculations. |
| [`ats_audit.py`](ats_audit.py) | Against-the-spread (ATS) prediction grading, edge-tier tables, and weekly trend analytics. |
| [`forecast_state.py`](forecast_state.py) | Synchronized Streamlit session state helpers for map clicks, sidebar selections, and weather overrides. |
| [`fantasy_roster.py`](fantasy_roster.py) | Fantasy roster catalog, scoring format calculations, bye-week checks, and manual/bulk roster management. |
| [`fantasy_pipeline.py`](fantasy_pipeline.py) | Optional Sleeper and Yahoo Fantasy API synchronization helpers. |
| [`feed_status.py`](feed_status.py) | Feed health status tracking and CSV/JSON export builders. |
| [`nfl_utils.py`](nfl_utils.py) | Canonical NFL team abbreviation normalization helpers. |
| [`a11y_helpers.py`](a11y_helpers.py) | Accessible map markers, legends, captions, and WCAG-aligned chart/table helpers. |
| [`data_manifest.json`](data_manifest.json) | Machine-readable model run timestamp, ingested seasons, latest completed week, and output CSV row counts. |
| [`weekly_predictions.csv`](weekly_predictions.csv) | Model-generated weekly matchup probabilities, predicted margins, and spread edges. |
| [`team_rankings.csv`](team_rankings.csv) | Power rankings and efficiency metrics for all 32 NFL teams. |
| [`model_metrics.csv`](model_metrics.csv) | Calibration and accuracy metrics (`accuracy`, Brier score, log loss) across model evaluations. |
| [`feature_weights.csv`](feature_weights.csv) | Standardized feature coefficients exported from the forecasting pipeline. |
| [`portfolio-metadata.json`](portfolio-metadata.json) | Standardized GitHub repository metadata manifest (`description`, `topics`, `homepage_url`, `entrypoint`, `live_demo_status`). |
| [`scripts/validate_readme_and_metadata.py`](scripts/validate_readme_and_metadata.py) | Zero-dependency CI validator checking README structure and `portfolio-metadata.json`. |
| [`scripts/sync_github_metadata.py`](scripts/sync_github_metadata.py) | Script syncing `portfolio-metadata.json` to GitHub repository settings (automated via `sync-metadata.yml` or invoked manually). |
| [`pyproject.toml`](pyproject.toml) | Source of truth for direct Python 3.11+ dependencies, Ruff rules, and pytest settings. |
| [`requirements.txt`](requirements.txt) | Exact-pinned Python 3.11 lockfile compiled from `pyproject.toml`. |
| [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) | GitHub Codespaces / VS Code Dev Container configuration installing `requirements.txt` and launching Streamlit on port `8501`. |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | CI workflow running Ruff lint/format checks, module compilation, import smoke checks, unit tests, and lockfile parity verification. |
| [`.github/workflows/docs-check.yml`](.github/workflows/docs-check.yml) | Read-only GitHub Actions workflow validating `README.md` and `portfolio-metadata.json`. |
| [`.github/workflows/sync-metadata.yml`](.github/workflows/sync-metadata.yml) | Automated GitHub Actions workflow syncing `portfolio-metadata.json` on pushes to `main` touching metadata or sync files (falling back to `--dry-run` with a warning if App credentials are absent) and manual `workflow_dispatch` using a short-lived GitHub App token (`Administration: write`). |
| [`.github/workflows/update.yml`](.github/workflows/update.yml) | Weekly scheduled and manual workflow refreshing model CSVs and `data_manifest.json` via pull request. |
| [`tests/`](tests/) | Automated unit, accessibility, pipeline freshness, fantasy sync, and metadata tests (`pytest`). |
| [`LICENSE`](LICENSE) | MIT License. |

## Local Setup & Running

### Option 1: GitHub Codespaces / Dev Container

Open the repository in GitHub Codespaces. [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) installs `requirements.txt`, opens `README.md` and `app.py`, and starts Streamlit on port `8501`.

### Option 2: Local Python 3.11+ Environment

1. Clone the repository and create a virtual environment:
   ```bash
   git clone https://github.com/redaxelnos/nfl-success-map.git
   cd nfl-success-map
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

3. Run automated tests, linting, and documentation/metadata checks:
   ```bash
   pip install ruff==0.17.6 pytest==9.2.0
   ruff check .
   ruff format --check .
   python -m pytest -v
   python scripts/validate_readme_and_metadata.py
   ```

## Data Sources & Provenance

| Dataset | Source | Pipeline / Artifact |
| :--- | :--- | :--- |
| NFL Game Schedules & Closing Lines | `nflverse-data` (`games.csv`) | Ingested by `update_model.py` into `weekly_predictions.csv` |
| NFL Play-by-Play EPA & Efficiency Metrics | `nflverse-data` (`play_by_play_{year}.parquet` / `.csv.gz`, 2023–2026) | Aggregated by `update_model.py` into `team_rankings.csv`, `model_metrics.csv`, and `feature_weights.csv` |
| Pipeline Run & Row-Count Provenance | Generated by `update_model.py` | Recorded in [`data_manifest.json`](data_manifest.json) |
| Optional Live Fantasy Rosters | Sleeper Public API / Yahoo Fantasy OAuth | Loaded on demand in `fantasy_pipeline.py` (demo and manual roster modes require no credentials) |

### Automated & Manual Refresh

- **Automated Weekly Update:** [`.github/workflows/update.yml`](.github/workflows/update.yml) runs every Tuesday at `10:00 UTC` (and manually via `workflow_dispatch`), executing `python update_model.py`, verifying freshness tests, and opening a pull request with updated CSVs and `data_manifest.json`.
- **Manual Local Refresh:** Run `python update_model.py` locally to regenerate predictions, rankings, metrics, feature weights, and `data_manifest.json`.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
