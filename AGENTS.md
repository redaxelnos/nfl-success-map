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
python -m py_compile a11y_helpers.py app.py fantasy_pipeline.py fantasy_roster.py update_model.py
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
import yfpy
import numpy
import sklearn
import yahoo_oauth
import update_model
import fantasy_pipeline
print('All nfl-success-map dependencies and modules imported successfully')
"
```

### 5. Unit Test Suite

Run the full unit test suite via `python -m pytest` (ensuring the repository root is on `sys.path`):

```bash
python -m pytest -v
```

## Additional Local Code Quality Checks

Run pre-commit hooks or auto-format with Ruff locally:

```bash
pre-commit run --all-files
ruff format .
```
