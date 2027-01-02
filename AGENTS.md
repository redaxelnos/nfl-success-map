# AGENTS.md

## Dependency Management

- `pyproject.toml` is the source of truth for direct runtime dependencies (`requires-python = ">=3.11"`).
- `requirements.txt` is an exact-pinned (`==`) lockfile compiled for Linux Python 3.11 (`x86_64-unknown-linux-gnu`) and must use LF line endings. Do not hand-edit `requirements.txt`.

### Regenerating `requirements.txt`

After adding, removing, or modifying a direct dependency in `pyproject.toml`, regenerate `requirements.txt` with:

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

To intentionally upgrade pinned package versions:

```bash
uv pip compile pyproject.toml --upgrade --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

### Verifying the Lockfile Locally

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt && git diff --exit-code requirements.txt
```

## Local Verification Commands

Run these commands from the repository root before opening a pull request. They match the checks executed in `.github/workflows/ci.yml`.

### 1. Install Python Dependencies and Verification Tools (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install ruff==0.17.6 pytest==9.2.0
```

### 2. Lint and Format Check (Ruff)

```bash
ruff check .
ruff format --check .
```

### 3. Syntax Compilation Check

```bash
python -m py_compile a11y_helpers.py app.py ats_audit.py fantasy_pipeline.py fantasy_roster.py feed_status.py forecast_state.py nfl_utils.py power_rankings.py slate_board.py update_model.py tests/*.py
```

### 4. Dependency and Module Import Smoke Check

Do not import `app.py` directly because it runs Streamlit page configuration and HTML injection at module top level. Verify all declared direct dependencies plus `update_model` and `fantasy_pipeline` instead:

```bash
python -c "
import streamlit
import pandas
import pyarrow
import requests
import folium
import streamlit_folium
import numpy
import sklearn
import yahoo_oauth
import update_model
import fantasy_pipeline
print('All nfl-success-map dependencies and modules imported successfully')
"
```

### 5. Workflow Timeout & Unit Test Suite

Run the workflow timeout enforcement test and full unit test suite via `python -m pytest` (ensuring the repository root is on `sys.path`):

```bash
python -m pytest -v tests/test_workflow_timeouts.py
python -m pytest -v
```

## Branch Workflow and Local Code Quality Checks

- **Pull requests only**: Submit all changes to `main` via pull requests rather than direct pushes or GitHub web uploads, which bypass local pre-commit hooks and pull request CI checks.
- **Repository ruleset**: Enforce a GitHub branch ruleset on `main` that requires pull requests before merging, blocks direct pushes/web uploads, and requires the `verify` status check from `.github/workflows/ci.yml`.
- **Pre-commit hooks**: Install the repository's `.pre-commit-config.yaml` hooks (including `ruff` and `ruff-format` pinned to `v0.17.6`) once per clone so formatting and linting run automatically on every local commit before pushing:

```bash
pre-commit install
pre-commit run --all-files
ruff format .
```

## Automated Data-Refresh Pull Requests

- `.github/workflows/update.yml` opens or updates pull requests on branch `automated/nfl-model-update` for updated CSV outputs and `data_manifest.json`.
- **Permissions**: The workflow keeps `GITHUB_TOKEN` read-only (`permissions: contents: read`) and mints a short-lived GitHub App token via `actions/create-github-app-token` using `vars.DATA_REFRESH_APP_ID` and `secrets.DATA_REFRESH_APP_PRIVATE_KEY` (`contents: write`, `pull-requests: write`). If running on a fork or falling back to `GITHUB_TOKEN`, enable **Settings -> Actions -> General -> Workflow permissions -> Allow GitHub Actions to create and approve pull requests** in GitHub repository settings; otherwise PR creation fails with `GitHub Actions is not permitted to create or approve pull requests`.
- **Failure fallback**: If token generation or PR creation fails, the workflow emits an actionable `::error::` annotation and uploads the updated CSVs and `data_manifest.json` as a 7-day fallback artifact (`nfl-model-update-fallback`) while still failing the run.
- **Manual `workflow_dispatch` verification**:

```bash
gh workflow run update.yml --ref main
```

- **CI trigger note**: Pull requests created with the default `GITHUB_TOKEN` do not automatically trigger `.github/workflows/ci.yml`. If a refresh PR is opened with `GITHUB_TOKEN`, close and reopen the PR or push a follow-up/empty commit to run `ci.yml` before merging (PRs opened with the configured GitHub App token trigger `ci.yml` automatically).

## Automated Repository Metadata Sync

- `.github/workflows/sync-metadata.yml` installs the commit-SHA-pinned `portfolio-docs-tooling` package, validates `README.md` and `portfolio-metadata.json`, and syncs repository `description`, `homepage_url`, and `topics` to GitHub on pushes to `main` touching `portfolio-metadata.json` or `.github/workflows/sync-metadata.yml`, as well as on manual `workflow_dispatch`.
- **Permissions and credentials**: The workflow keeps `GITHUB_TOKEN` read-only (`permissions: contents: read` at both workflow and job levels) and mints a short-lived GitHub App token via `actions/create-github-app-token` requesting only `permission-administration: write`. Configure either dedicated App credentials (`vars.METADATA_SYNC_APP_ID` and `secrets.METADATA_SYNC_APP_PRIVATE_KEY`) or the shared portfolio App credentials (`vars.DATA_REFRESH_APP_ID` and `secrets.DATA_REFRESH_APP_PRIVATE_KEY`) with `Administration: write` enabled on the repository installation (optional fallback: `secrets.METADATA_SYNC_TOKEN`).
- **Dry-run fallback vs. manual runs**: On `push` to `main` when App credentials (and fallback secret) are not configured, the workflow skips token minting, emits a `::warning::` annotation, and runs `sync-github-metadata --dry-run --repo "${{ github.repository }}"` so validation passes without mutating GitHub. On `workflow_dispatch` without credentials, the workflow fails with exit code `1` and an actionable `::error::` annotation.
- **Local verification**:

```bash
pip install --no-deps "portfolio-docs-tooling @ git+https://github.com/redaxelnos/econ_dev.git@5ffd4ba7db71780454aa37b6edfe82a3ff31f03e#subdirectory=packages/portfolio-docs-tooling"
validate-readme-and-metadata
sync-github-metadata --dry-run
```
