import json
import os
import stat
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import fantasy_pipeline

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PATH = os.path.join(REPO_ROOT, "app.py")

MOCK_YAHOO_CREDS = {
    "consumer_key": "mock-consumer-key",
    "consumer_secret": "mock-consumer-secret",
    "access_token": "mock-access-token",
    "refresh_token": "mock-refresh-token",
    "token_type": "bearer",
    "token_time": 9999999999.0,
}

MOCK_ROSTER_DF = pd.DataFrame(
    [
        {
            "League": "KP league",
            "Fantasy_Team": "Owner Squad",
            "Player": "Patrick Mahomes",
            "NFL_Team": "KC",
            "Real_Pos": "QB",
            "Fantasy_Slot": "QB",
            "Health_Status": "Healthy",
            "Player_ID": "30123",
        }
    ]
)

MOCK_LEAGUE_META = {
    "KP league": {
        "league_key": "449.l.859017",
        "settings": {"IR": 1, "BN": 6, "QB": 1},
        "waivers": {"QB": [], "RB": [], "WR": []},
    }
}


def _mock_offline_network():
    """Context manager stack to avoid slow external HTTP requests during AppTest runs."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {}

    orig_read_csv = pd.read_csv

    def _safe_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, str) and filepath_or_buffer.startswith("http"):
            return pd.DataFrame()
        return orig_read_csv(filepath_or_buffer, *args, **kwargs)

    return (
        patch("requests.get", return_value=mock_resp),
        patch("pandas.read_csv", side_effect=_safe_read_csv),
    )


def _run_apptest_in_workdir(
    workdir, secrets_dict=None, mock_user=None, active_view="Fantasy Manager"
):
    prev_cwd = os.getcwd()
    prev_umask = os.umask(0o022)
    os.chdir(workdir)
    try:
        st.cache_data.clear()
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        if active_view is not None:
            at.session_state["active_view"] = active_view
        if secrets_dict is not None:
            for key, val in secrets_dict.items():
                at.secrets[key] = val

        req_patch, csv_patch = _mock_offline_network()
        with req_patch, csv_patch:
            if mock_user is not None:
                with patch.object(st, "user", mock_user):
                    at.run()
            else:
                at.run()
        return at
    finally:
        os.umask(prev_umask)
        os.chdir(prev_cwd)


class TestFantasyPipelineInMemoryOAuth:
    def test_get_authenticated_session_uses_in_memory_credentials_and_no_disk_writes(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        fake_oauth = MagicMock()
        fake_oauth.token_is_valid.return_value = True

        with patch.object(fantasy_pipeline, "OAuth2", return_value=fake_oauth) as mock_oauth2:
            session = fantasy_pipeline.get_authenticated_session(MOCK_YAHOO_CREDS)

        assert session is fake_oauth
        mock_oauth2.assert_called_once_with(
            "mock-consumer-key",
            "mock-consumer-secret",
            access_token="mock-access-token",
            refresh_token="mock-refresh-token",
            token_type="bearer",
            token_time=9999999999.0,
            store_file=False,
            browser_callback=False,
        )
        assert not (tmp_path / "oauth2.json").exists()
        assert not (tmp_path / "secrets.json").exists()

    def test_get_authenticated_session_accepts_json_string(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        fake_oauth = MagicMock()
        fake_oauth.token_is_valid.return_value = True

        with patch.object(fantasy_pipeline, "OAuth2", return_value=fake_oauth) as mock_oauth2:
            fantasy_pipeline.get_authenticated_session(json.dumps(MOCK_YAHOO_CREDS))

        mock_oauth2.assert_called_once()
        assert mock_oauth2.call_args.kwargs["store_file"] is False
        assert mock_oauth2.call_args.kwargs["browser_callback"] is False
        assert not (tmp_path / "oauth2.json").exists()

    @pytest.mark.parametrize(
        "bad_creds",
        [
            None,
            {},
            {"consumer_key": "only-one-key"},
            "{not valid json",
            "",
        ],
    )
    def test_get_authenticated_session_rejects_missing_or_malformed_credentials(self, bad_creds):
        with patch.object(fantasy_pipeline, "OAuth2") as mock_oauth2, pytest.raises(ValueError):
            fantasy_pipeline.get_authenticated_session(bad_creds)
        mock_oauth2.assert_not_called()

    def test_fetch_complete_fantasy_state_passes_credentials_in_memory(self):
        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.json.return_value = {
            "fantasy_content": {
                "users": {
                    "0": {"user": [{}, {"games": {"0": {"game": [{}, {"teams": {"count": 0}}]}}}]}
                }
            }
        }
        fake_oauth = MagicMock()
        fake_oauth.session.get.return_value = fake_response

        with patch.object(
            fantasy_pipeline, "get_authenticated_session", return_value=fake_oauth
        ) as mock_auth:
            df, meta = fantasy_pipeline.fetch_complete_fantasy_state(MOCK_YAHOO_CREDS)

        mock_auth.assert_called_once_with(MOCK_YAHOO_CREDS)
        assert df.empty
        assert meta == {}


class TestAppSecretsAndLeagueAuthGate:
    def test_unauthenticated_yahoo_dict_secret_writes_no_oauth2_file_and_skips_yahoo_api(
        self, tmp_path
    ):
        with patch(
            "fantasy_pipeline.fetch_complete_fantasy_state",
            return_value=(MOCK_ROSTER_DF, MOCK_LEAGUE_META),
        ) as mock_fetch:
            at = _run_apptest_in_workdir(tmp_path, secrets_dict={"yahoo": MOCK_YAHOO_CREDS})

            assert not at.exception
            oauth_path = tmp_path / "oauth2.json"
            assert (
                not oauth_path.exists() or (stat.S_IMODE(os.stat(oauth_path).st_mode) & 0o077) == 0
            )
            assert not oauth_path.exists()
            mock_fetch.assert_not_called()

            # Public sections remain visible and unauthenticated visitors default to Demo Roster
            assert any("Official NFL Schedule" in t.value for t in at.title)
            assert at.session_state["fantasy_roster_mode"] == "demo"
            assert not any("Force Real-Time Sync" in (b.label or "") for b in at.button)

            # Model Performance view remains publicly accessible without auth
            at_perf = _run_apptest_in_workdir(
                tmp_path,
                secrets_dict={"yahoo": MOCK_YAHOO_CREDS},
                active_view="Model Performance",
            )
            assert not at_perf.exception
            assert any("Model Calibration & Accuracy Audit" in h.value for h in at_perf.header)
            mock_fetch.assert_not_called()

            # Switching to locked Live Yahoo Sync displays the auth gate and all three fallback buttons
            at.session_state["fantasy_roster_mode"] = "yahoo"
            at.session_state["fantasy_mode_switcher"] = "yahoo"
            req_patch, csv_patch = _mock_offline_network()
            with req_patch, csv_patch:
                at.run()

            assert not at.exception
            mock_fetch.assert_not_called()
            assert any("Private Yahoo Fantasy league views are locked" in i.value for i in at.info)
            button_labels = [b.label for b in at.button]
            assert "Switch to Demo Roster" in button_labels
            assert "Sync Sleeper Leagues" in button_labels
            assert "Open Manual Roster Builder" in button_labels
            assert not any("Force Real-Time Sync" in (lbl or "") for lbl in button_labels)

            # Clicking Sync Sleeper Leagues switches directly to Sleeper mode
            next(b for b in at.button if b.label == "Sync Sleeper Leagues").click()
            with req_patch, csv_patch:
                at.run()

            assert not at.exception
            assert at.session_state["fantasy_roster_mode"] == "sleeper"
            mock_fetch.assert_not_called()

    def test_unauthenticated_yahoo_keys_json_string_writes_no_oauth2_file_and_skips_yahoo_api(
        self, tmp_path
    ):
        with patch(
            "fantasy_pipeline.fetch_complete_fantasy_state",
            return_value=(MOCK_ROSTER_DF, MOCK_LEAGUE_META),
        ) as mock_fetch:
            at = _run_apptest_in_workdir(
                tmp_path, secrets_dict={"YAHOO_KEYS": json.dumps(MOCK_YAHOO_CREDS)}
            )

        assert not at.exception
        assert not (tmp_path / "oauth2.json").exists()
        assert at.session_state["fantasy_roster_mode"] == "demo"
        mock_fetch.assert_not_called()

    def test_malformed_yahoo_keys_fails_closed(self, tmp_path):
        with patch(
            "fantasy_pipeline.fetch_complete_fantasy_state",
            return_value=(MOCK_ROSTER_DF, MOCK_LEAGUE_META),
        ) as mock_fetch:
            at = _run_apptest_in_workdir(
                tmp_path,
                secrets_dict={
                    "YAHOO_KEYS": "{malformed-json",
                    "FANTASY_ADMIN_PASSCODE": "secret-pass",
                },
            )
            assert at.session_state["fantasy_roster_mode"] == "demo"

            # Explicitly switch to Yahoo mode to test passcode unlock with malformed credentials
            at.session_state["fantasy_roster_mode"] = "yahoo"
            at.session_state["fantasy_mode_switcher"] = "yahoo"
            req_patch, csv_patch = _mock_offline_network()
            with req_patch, csv_patch:
                at.run()

            next(t for t in at.text_input if t.label == "League Manager Passcode").set_value(
                "secret-pass"
            )
            next(b for b in at.button if b.label == "Unlock Private League Data").click()
            with req_patch, csv_patch:
                at.run()

        assert not at.exception
        assert not (tmp_path / "oauth2.json").exists()
        mock_fetch.assert_not_called()
        assert any(
            "Demo Roster" in i.value
            and "Sleeper Sync" in i.value
            and "Manual Roster Builder" in i.value
            for i in at.info
        )

    def test_passcode_auth_rejects_wrong_passcode_and_unlocks_with_correct_passcode(self, tmp_path):
        with patch(
            "fantasy_pipeline.fetch_complete_fantasy_state",
            return_value=(MOCK_ROSTER_DF, MOCK_LEAGUE_META),
        ) as mock_fetch:
            at = _run_apptest_in_workdir(
                tmp_path,
                secrets_dict={
                    "yahoo": MOCK_YAHOO_CREDS,
                    "FANTASY_ADMIN_PASSCODE": "owner-only-passcode",
                },
            )
            assert not at.exception
            assert at.session_state["fantasy_roster_mode"] == "demo"
            mock_fetch.assert_not_called()

            # Switch to locked Yahoo mode
            at.session_state["fantasy_roster_mode"] = "yahoo"
            at.session_state["fantasy_mode_switcher"] = "yahoo"
            req_patch, csv_patch = _mock_offline_network()
            with req_patch, csv_patch:
                at.run()

            assert not at.exception
            mock_fetch.assert_not_called()
            assert not any("Force Real-Time Sync" in (b.label or "") for b in at.button)

            # Wrong passcode fails closed
            next(t for t in at.text_input if t.label == "League Manager Passcode").set_value(
                "wrong-passcode"
            )
            next(b for b in at.button if b.label == "Unlock Private League Data").click()
            with req_patch, csv_patch:
                at.run()

            assert not at.exception
            mock_fetch.assert_not_called()
            assert any("Invalid passcode" in e.value for e in at.error)

            # Correct passcode unlocks private fantasy view and passes in-memory dict
            next(t for t in at.text_input if t.label == "League Manager Passcode").set_value(
                "owner-only-passcode"
            )
            next(b for b in at.button if b.label == "Unlock Private League Data").click()
            with req_patch, csv_patch:
                at.run()

            assert not at.exception
            assert not (tmp_path / "oauth2.json").exists()
            mock_fetch.assert_called_once()
            passed_creds = mock_fetch.call_args.args[0]
            assert isinstance(passed_creds, dict)
            assert passed_creds["consumer_key"] == "mock-consumer-key"
            assert any(sb.label == "Select Active Fantasy League:" for sb in at.selectbox)
            assert any("Force Real-Time Sync" in (b.label or "") for b in at.button)

    def test_oidc_allowlist_authorizes_owner_and_blocks_other_users(self, tmp_path):
        unauthorized_user = SimpleNamespace(
            is_logged_in=True, get=lambda k, d=None: "stranger@example.com" if k == "email" else d
        )
        with patch(
            "fantasy_pipeline.fetch_complete_fantasy_state",
            return_value=(MOCK_ROSTER_DF, MOCK_LEAGUE_META),
        ) as mock_fetch:
            at_blocked = _run_apptest_in_workdir(
                tmp_path,
                secrets_dict={
                    "yahoo": MOCK_YAHOO_CREDS,
                    "FANTASY_ALLOWED_EMAILS": ["owner@example.com"],
                },
                mock_user=unauthorized_user,
            )

        assert not at_blocked.exception
        assert at_blocked.session_state["fantasy_roster_mode"] == "demo"
        mock_fetch.assert_not_called()

        authorized_user = SimpleNamespace(
            is_logged_in=True, get=lambda k, d=None: "Owner@Example.com" if k == "email" else d
        )
        with patch(
            "fantasy_pipeline.fetch_complete_fantasy_state",
            return_value=(MOCK_ROSTER_DF, MOCK_LEAGUE_META),
        ) as mock_fetch:
            at_allowed = _run_apptest_in_workdir(
                tmp_path,
                secrets_dict={
                    "yahoo": MOCK_YAHOO_CREDS,
                    "FANTASY_ALLOWED_EMAILS": ["owner@example.com"],
                },
                mock_user=authorized_user,
            )

        assert not at_allowed.exception
        assert not (tmp_path / "oauth2.json").exists()
        assert at_allowed.session_state["fantasy_roster_mode"] == "yahoo"
        mock_fetch.assert_called_once()
        assert any(sb.label == "Select Active Fantasy League:" for sb in at_allowed.selectbox)
