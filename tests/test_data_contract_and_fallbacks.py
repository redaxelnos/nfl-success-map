"""Data contract and silent-fallback remediation tests for nfl-success-map."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data_manifest.json"


def test_manifest_v2_registers_all_four_canonical_csvs() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["contract_version"] == "2.0"
    assert manifest["repository"] == "redaxelnos/nfl-success-map"
    # Backwards-compatible legacy fields preserved
    assert "last_run_utc" in manifest
    assert "row_counts" in manifest

    dataset_ids = {entry["dataset_id"] for entry in manifest["datasets"]}
    assert dataset_ids == {
        "weekly_predictions",
        "team_rankings",
        "model_metrics",
        "feature_weights",
    }
    for entry in manifest["datasets"]:
        assert entry["provenance_status"] == "verified"
        assert len(entry["sha256"]) == 64


def test_contract_validator_passes_nfl_manifest() -> None:
    pdc = pytest.importorskip("portfolio_data_contract")
    report = pdc.verify_manifest(MANIFEST_PATH, repo_root=REPO_ROOT)
    assert report.ok, report.errors

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "portfolio_data_contract.cli",
            "--manifest",
            str(MANIFEST_PATH),
            "--repo-root",
            str(REPO_ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_app_remediates_hardcoded_metrics_and_silent_fallbacks() -> None:
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    # Hardcoded fallback metrics must be removed
    assert "65.4, 0.215, 0.612" not in app_src
    # Must NOT silently substitute prior-season stats with feed_ok
    assert "for yr in [year, year - 1]:" not in app_src
    # Must render shared degraded-provenance banner
    assert "_render_contract_provenance_banner" in app_src
    assert "portfolio_data_contract.runtime" in app_src
    # Must tag fallback team ratings with degraded provenance
    assert 'df.attrs["provenance_status"] = "degraded"' in app_src


def test_fantasy_roster_tags_fallback_catalog_as_degraded() -> None:
    roster_src = (REPO_ROOT / "fantasy_roster.py").read_text(encoding="utf-8")
    assert '"provenance_status": "degraded"' in roster_src
    assert '"is_fallback": True' in roster_src
