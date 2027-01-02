import ast
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import update_model  # noqa: E402


def _load_app_helpers():
    """Extract pure helper functions from app.py without executing Streamlit UI code."""
    app_source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(app_source)
    target_names = {"get_pipeline_freshness_label", "get_max_completed_week"}
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in target_names
    ]
    assert {node.name for node in selected} == target_names
    mod = ast.Module(body=selected, type_ignores=[])
    namespace = {
        "os": os,
        "json": json,
        "datetime": datetime,
        "pd": pd,
    }
    exec(compile(mod, str(REPO_ROOT / "app.py"), "exec"), namespace)
    return (
        namespace["get_pipeline_freshness_label"],
        namespace["get_max_completed_week"],
    )


def test_august_season_boundary():
    utc = datetime.UTC
    assert update_model.get_active_nfl_season(datetime.datetime(2027, 1, 15, tzinfo=utc)) == 2026
    assert update_model.get_active_nfl_season(datetime.datetime(2027, 2, 10, tzinfo=utc)) == 2026
    assert update_model.get_active_nfl_season(datetime.datetime(2027, 7, 31, tzinfo=utc)) == 2026
    assert update_model.get_active_nfl_season(datetime.datetime(2026, 8, 1, tzinfo=utc)) == 2026
    assert update_model.get_active_nfl_season(datetime.datetime(2026, 12, 29, tzinfo=utc)) == 2026


def test_invalid_schedule_url_raises_and_exits_nonzero(tmp_path):
    csv_files = [
        "weekly_predictions.csv",
        "team_rankings.csv",
        "model_metrics.csv",
        "feature_weights.csv",
    ]
    for fname in csv_files:
        (tmp_path / fname).write_text("col\noriginal\n", encoding="utf-8")

    env = os.environ.copy()
    env["NFLVERSE_SCHEDULE_URL"] = "file:///nonexistent/path/games.csv"
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "update_model.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not (tmp_path / "data_manifest.json").exists()
    for fname in csv_files:
        assert (tmp_path / fname).read_text(encoding="utf-8") == "col\noriginal\n"


def test_invalid_pbp_url_raises():
    with pytest.raises((OSError, RuntimeError, ValueError)):
        update_model.load_nflverse_pbp(
            [2026],
            pbp_url_template="file:///nonexistent/play_by_play_{year}.parquet",
        )


def test_manifest_and_csv_schemas():
    manifest_path = REPO_ROOT / "data_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "last_run_utc" in manifest
    assert manifest["season"] >= 2026
    assert manifest["latest_completed_week"] > 11
    assert set(manifest["row_counts"].keys()) == set(update_model.OUTPUT_CSV_SCHEMAS.keys())

    for filename, expected_cols in update_model.OUTPUT_CSV_SCHEMAS.items():
        df = pd.read_csv(REPO_ROOT / filename)
        assert list(df.columns) == expected_cols
        assert manifest["row_counts"][filename] == len(df)


def _reject_duplicate_json_keys(pairs):
    obj = {}
    for key, value in pairs:
        assert key not in obj, f"Duplicate JSON key detected in data_manifest.json: {key!r}"
        obj[key] = value
    return obj


def test_published_data_integrity_and_unique_keys():
    manifest_text = (REPO_ROOT / "data_manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_text, object_pairs_hook=_reject_duplicate_json_keys)
    assert isinstance(manifest.get("last_run_utc"), str) and manifest["last_run_utc"]

    weekly = pd.read_csv(REPO_ROOT / "weekly_predictions.csv")
    rankings = pd.read_csv(REPO_ROOT / "team_rankings.csv")
    weights = pd.read_csv(REPO_ROOT / "feature_weights.csv")
    metrics = pd.read_csv(REPO_ROOT / "model_metrics.csv")

    assert manifest["row_counts"] == {
        "weekly_predictions.csv": len(weekly),
        "team_rankings.csv": len(rankings),
        "model_metrics.csv": len(metrics),
        "feature_weights.csv": len(weights),
    }

    # Weekly predictions: 272 unique game_id rows and consistent market_margin sign convention
    assert len(weekly) == 272
    assert weekly["game_id"].notna().all()
    assert weekly["game_id"].is_unique, "weekly_predictions.csv contains duplicate game_id rows"
    sign_conflicts = [
        gid
        for gid, grp in weekly.groupby("game_id")
        if len({(1 if x > 0 else -1 if x < 0 else 0) for x in grp["market_margin"].dropna()}) > 1
    ]
    assert sign_conflicts == [], f"Conflicting market_margin signs for games: {sign_conflicts[:5]}"
    valid_lines = weekly[["model_margin", "market_margin"]].dropna()
    assert not valid_lines.empty
    assert valid_lines["model_margin"].corr(valid_lines["market_margin"]) > 0.5

    # Team rankings: 32 unique team abbreviations
    assert len(rankings) == 32
    assert rankings["abbr"].notna().all()
    assert rankings["abbr"].is_unique, "team_rankings.csv contains duplicate abbr rows"

    # Feature weights: 9 unique feature names
    assert len(weights) == 9
    assert weights["Feature"].notna().all()
    assert weights["Feature"].is_unique, "feature_weights.csv contains duplicate Feature rows"

    # Model metrics: no duplicate date rows
    assert metrics["date"].notna().all()
    assert metrics["date"].is_unique, "model_metrics.csv contains duplicate date rows"


def test_app_freshness_label_uses_manifest_then_metrics_fallback(tmp_path):
    get_freshness, _ = _load_app_helpers()
    manifest_file = tmp_path / "data_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "last_run_utc": "2026-12-29T18:57:01Z",
                "season": 2026,
                "latest_completed_week": 16,
            }
        ),
        encoding="utf-8",
    )
    metrics_df = pd.DataFrame([{"date": "2026-11-24", "accuracy": 0.638}])

    # Primary: reads data_manifest.json
    label = get_freshness(str(manifest_file), metrics_df)
    assert "Dec 29, 2026 18:57 UTC" in label
    assert "Week 16" in label

    # Fallback 1: missing manifest falls back to latest model_metrics.csv date
    fallback_label = get_freshness(str(tmp_path / "missing.json"), metrics_df)
    assert "Nov 24, 2026" in fallback_label

    # Fallback 2: missing both falls back to Baseline Mock
    empty_label = get_freshness(str(tmp_path / "missing.json"), pd.DataFrame())
    assert empty_label == "Baseline Mock"

    # Guardrail: app.py must not use os.path.getmtime for freshness
    app_source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "os.path.getmtime" not in app_source


def test_app_max_completed_week_detects_staleness_with_prepopulated_week18():
    _, get_max_completed_week = _load_app_helpers()
    # Stale CSV: rows exist through Week 18, but results stop at Week 11
    stale_df = pd.DataFrame(
        [
            {"season": 2026, "week": 11, "result": 7.0},
            {"season": 2026, "week": 12, "result": None},
            {"season": 2026, "week": 18, "result": None},
        ]
    )
    default_week = 17
    max_completed = get_max_completed_week(stale_df, 2026)
    assert max_completed == 11
    assert max_completed < default_week - 1

    # Fresh CSV: results through Week 16 when DEFAULT_WEEK is 17
    fresh_df = pd.DataFrame(
        [
            {"season": 2026, "week": 16, "result": -3.0},
            {"season": 2026, "week": 17, "result": None},
            {"season": 2026, "week": 18, "result": None},
        ]
    )
    max_completed_fresh = get_max_completed_week(fresh_df, 2026)
    assert max_completed_fresh == 16
    assert not (max_completed_fresh < default_week - 1)


def test_workflow_and_requirements_guardrails():
    import yaml

    wf_path = REPO_ROOT / ".github" / "workflows" / "update.yml"
    workflow = wf_path.read_text(encoding="utf-8")
    assert "nfl_data_py" not in workflow
    assert "pyarrow" in workflow
    assert "|| true" not in workflow
    assert "data_manifest.json" in workflow
    assert re.search(r"peter-evans/create-pull-request@[0-9a-f]{40}\b", workflow)
    assert "git push" not in workflow

    parsed_wf = yaml.safe_load(workflow)
    on_block = parsed_wf.get(True, parsed_wf.get("on", {}))
    assert on_block["push"]["branches"] == ["main"]

    reqs = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "nfl_data_py" not in reqs
    assert "pyarrow" in reqs


def test_update_workflow_actions_pinned_to_full_sha():
    import yaml

    wf_path = REPO_ROOT / ".github" / "workflows" / "update.yml"
    parsed_wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    sha_pattern = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")

    uses_entries = []
    for job in parsed_wf.get("jobs", {}).values():
        if "uses" in job:
            uses_entries.append(job["uses"])
        uses_entries.extend(step["uses"] for step in job.get("steps", []) if "uses" in step)

    assert uses_entries, "Expected at least one action 'uses:' entry in update.yml"
    for entry in uses_entries:
        assert sha_pattern.match(entry), (
            f"Workflow action '{entry}' in {wf_path.name} is not pinned to a 40-char commit SHA"
        )


def test_update_workflow_uses_github_app_token_and_read_only_github_token():
    import yaml

    wf_path = REPO_ROOT / ".github" / "workflows" / "update.yml"
    parsed_wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    update_job = parsed_wf["jobs"]["update"]

    assert update_job["permissions"] == {"contents": "read"}

    steps = update_job["steps"]
    token_idx = next(
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/create-github-app-token@")
    )
    pr_idx = next(
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("peter-evans/create-pull-request@")
    )
    assert token_idx < pr_idx

    token_step = steps[token_idx]
    assert token_step["id"] == "app-token"
    assert token_step["with"]["client-id"] == "${{ vars.DATA_REFRESH_APP_ID }}"
    assert token_step["with"]["private-key"] == "${{ secrets.DATA_REFRESH_APP_PRIVATE_KEY }}"
    assert token_step["with"]["permission-contents"] == "write"
    assert token_step["with"]["permission-pull-requests"] == "write"

    pr_step = steps[pr_idx]
    assert pr_step["uses"] == (
        "peter-evans/create-pull-request@e5b5aa8e18f676760a46ca8f5678522165749f77"
    )
    assert pr_step["with"]["token"] == "${{ steps.app-token.outputs.token }}"


def test_update_workflow_has_pr_failure_annotation_and_artifact_fallback():
    import yaml

    wf_path = REPO_ROOT / ".github" / "workflows" / "update.yml"
    parsed_wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    steps = parsed_wf["jobs"]["update"]["steps"]

    pr_idx = next(
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("peter-evans/create-pull-request@")
    )
    assert steps[pr_idx].get("id") == "create-pr"

    trailing_steps = steps[pr_idx + 1 :]
    annotation_step = next(
        step
        for step in trailing_steps
        if "Allow GitHub Actions to create and approve pull requests" in str(step.get("run", ""))
    )
    assert "::error" in annotation_step["run"]
    assert "failure()" in str(annotation_step.get("if", ""))
    assert "steps.create-pr.outcome == 'failure'" in str(annotation_step.get("if", ""))

    upload_step = next(
        step
        for step in trailing_steps
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert upload_step["uses"] == (
        "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
    )
    assert "failure()" in str(upload_step.get("if", ""))
    assert upload_step["with"]["retention-days"] == 7
    assert "data_manifest.json" in str(upload_step["with"]["path"])


def _write_synthetic_pipeline_fixtures(tmp_path: Path, years: list[int]) -> tuple[Path, str]:
    """Generate deterministic local schedule and PBP parquet fixtures for all 32 teams."""
    import numpy as np

    rng = np.random.default_rng(2026)
    teams = sorted(update_model.TEAM_CONF.keys())
    assert len(teams) == 32
    team_strength = {
        team: float(s) for team, s in zip(teams, np.linspace(-1.2, 1.2, 32), strict=True)
    }

    active_year = years[-1]
    sched_rows = []

    for year in years:
        pbp_rows = []
        # 2 completed weeks per season (32 games/season = 128 completed games across 4 seasons)
        # plus 1 upcoming week in active_year so predictions & Monte Carlo execute end to end.
        weeks = [1, 2, 3] if year == active_year else [1, 2]
        for week in weeks:
            rotated = teams[(week * 3) % 32 :] + teams[: (week * 3) % 32]
            for idx in range(0, 32, 2):
                home, away = rotated[idx], rotated[idx + 1]
                if (idx // 2 + week) % 2 == 1:
                    home, away = away, home
                game_id = f"{year}_{week:02d}_{away}_{home}"
                true_diff = 1.5 + 4.5 * (team_strength[home] - team_strength[away])
                spread_line = round(float(true_diff + rng.normal(0.0, 1.0)), 1)
                total_line = round(float(45.0 + rng.normal(0.0, 2.5)), 1)

                is_upcoming = year == active_year and week == 3
                if is_upcoming:
                    result = np.nan
                else:
                    # Keep home/away win labels balanced across every week for TimeSeriesSplit CV
                    raw_margin = true_diff + float(rng.normal(0.0, 6.0))
                    if abs(raw_margin) < 1.0:
                        raw_margin = 3.0 if (idx // 2) % 2 == 0 else -3.0
                    result = round(raw_margin, 1)

                sched_rows.append(
                    {
                        "game_id": game_id,
                        "season": year,
                        "game_type": "REG",
                        "week": week,
                        "home_team": home,
                        "away_team": away,
                        "result": result,
                        "spread_line": spread_line,
                        "total_line": total_line,
                    }
                )

                if not is_upcoming:
                    for offense, defense in ((home, away), (away, home)):
                        edge = team_strength[offense] - team_strength[defense]
                        # Early-down pass play
                        pbp_rows.append(
                            {
                                "game_id": game_id,
                                "season": year,
                                "week": week,
                                "posteam": offense,
                                "defteam": defense,
                                "pass": 1,
                                "rush": 0,
                                "qtr": 1,
                                "wp": 0.5,
                                "down": 1.0,
                                "epa": float(0.08 + 0.18 * edge + rng.normal(0.0, 0.05)),
                                "yards_gained": 22.0 if edge > 0 else 8.0,
                                "interception": 1.0 if edge < -0.8 else 0.0,
                                "fumble": 0.0,
                                "fumble_lost": 0.0,
                            }
                        )
                        # Rush play
                        pbp_rows.append(
                            {
                                "game_id": game_id,
                                "season": year,
                                "week": week,
                                "posteam": offense,
                                "defteam": defense,
                                "pass": 0,
                                "rush": 1,
                                "qtr": 2,
                                "wp": 0.5,
                                "down": 2.0,
                                "epa": float(-0.02 + 0.12 * edge + rng.normal(0.0, 0.05)),
                                "yards_gained": 14.0 if edge > 0.2 else 4.0,
                                "interception": 0.0,
                                "fumble": 1.0 if edge < -1.0 else 0.0,
                                "fumble_lost": 1.0 if edge < -1.0 else 0.0,
                            }
                        )

        pd.DataFrame(pbp_rows)[update_model.PBP_COLUMNS].to_parquet(
            tmp_path / f"play_by_play_{year}.parquet", index=False
        )

    schedule_path = tmp_path / "games.parquet"
    pd.DataFrame(sched_rows)[update_model.SCHEDULE_COLUMNS].to_parquet(schedule_path, index=False)
    return schedule_path, str(tmp_path / "play_by_play_{year}.parquet")


def test_synthetic_pipeline_end_to_end_outputs_and_manifest(tmp_path):
    current_year = update_model.get_active_nfl_season()
    years = [current_year - 3, current_year - 2, current_year - 1, current_year]
    schedule_path, pbp_template = _write_synthetic_pipeline_fixtures(tmp_path, years)

    env = os.environ.copy()
    env["NFLVERSE_SCHEDULE_URL"] = str(schedule_path)
    env["NFLVERSE_PBP_URL_TEMPLATE"] = pbp_template

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "update_model.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"update_model.py failed on synthetic fixtures:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    manifest_path = tmp_path / "data_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["season"] == current_year
    assert manifest["seasons_ingested"] == years
    assert manifest["latest_completed_week"] == 2
    assert set(manifest["row_counts"].keys()) == set(update_model.OUTPUT_CSV_SCHEMAS.keys())

    generated = {}
    for filename, expected_cols in update_model.OUTPUT_CSV_SCHEMAS.items():
        csv_path = tmp_path / filename
        assert csv_path.exists(), f"Expected generated artifact {filename}"
        df = pd.read_csv(csv_path)
        assert list(df.columns) == expected_cols
        assert manifest["row_counts"][filename] == len(df)
        assert len(df) > 0
        generated[filename] = df

    rankings = generated["team_rankings.csv"]
    assert len(rankings) == 32
    assert rankings["abbr"].is_unique
    assert rankings["OffEPA"].notna().all()
    assert rankings["DefEPA"].notna().all()
    assert set(rankings["Conf"]) == {"AFC", "NFC"}
    assert rankings["Div"].notna().all()

    weekly = generated["weekly_predictions.csv"]
    assert len(weekly) == 48  # 32 completed (weeks 1-2) + 16 upcoming (week 3)
    assert weekly["game_id"].is_unique

    assert len(generated["feature_weights.csv"]) == 9
    assert len(generated["model_metrics.csv"]) == 1
