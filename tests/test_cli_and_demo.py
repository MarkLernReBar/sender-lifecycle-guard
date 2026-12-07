"""Behavioral tests for CLI subcommands and offline demonstration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sender_lifecycle_guard.cli import main, run_offline_demo


def test_cli_route_resolves_pin_first_with_aliases_and_sql_predicate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(
        [
            "route",
            "--enrollment-sender",
            "rep-b@acme.example",
            "--pinned-email",
            "rep-a@acme.example",
            "--pinned-name",
            "Rep A",
            "--pinned-source",
            "reviewer_pick",
            "--status",
            "pending",
            "--alias",
            "acme.example=mail.acme.example",
            "--filter-sender",
            "rep-a@mail.acme.example",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["parity"] is True
    assert payload["display_sender"]["email"] == "rep-a@mail.acme.example"
    assert payload["dispatch_sender"]["email"] == "rep-a@mail.acme.example"
    assert payload["filter_matched"] is True
    assert "LOWER(COALESCE" in payload["sql_predicate"]["sql"]


def test_cli_preview_freeze_sample_and_json_file_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["preview-freeze", "--strategy", "reassign", "--json"])
    assert rc == 0
    sample_out = json.loads(capsys.readouterr().out)
    assert sample_out["strategy"] == "reassign"
    assert sample_out["frozen_counts"]["enrollments"] == 2
    assert len(sample_out["hashes"]["inventory_hash"]) == 64
    assert len(sample_out["hashes"]["request_hash"]) == 64

    workload = tmp_path / "workload.json"
    workload.write_text(
        json.dumps(
            {
                "organization_id": "org-file",
                "departed_sender_email": "alice@northwind.example",
                "enrollments": [
                    {
                        "enrollment_id": "e-100",
                        "sender_email_override": "alice@northwind.example",
                        "assigned_rep_email": "alice@northwind.example",
                        "refill_lane_id": "lane-1",
                        "current_step_id": "step-1",
                    }
                ],
                "approvals": [
                    {
                        "approval_id": "a-100",
                        "enrollment_id": "e-100",
                        "sender_email": "alice@northwind.example",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rc_file = main(
        ["preview-freeze", "--input", str(workload), "--strategy", "stop", "--json"]
    )
    assert rc_file == 0
    file_out = json.loads(capsys.readouterr().out)
    assert file_out["strategy"] == "stop"
    assert file_out["items"] == 1
    assert file_out["frozen_counts"]["approvals"] == 1


def test_cli_demo_runs_fast_offline_and_returns_complete_proof(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["demo", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["routing_parity"]["parity"] is True
    assert report["stale_preview_rejected"] == "stale_transition_inventory"
    assert report["execution"]["status"] == "confirmed"
    assert len(report["execution"]["reassigned_enrollments"]) == 3
    assert report["elapsed_ms"] < 100.0


def test_cli_demo_human_output_succeeds(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["demo"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text
    assert "stale_transition_inventory" in text


def test_cli_returns_exit_code_2_on_invalid_alias_or_over_capacity(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_alias = main(["route", "--alias", "missing-equals"])
    assert rc_alias == 2
    assert "error:" in capsys.readouterr().err

    rc_cap = main(["preview-freeze", "--strategy", "reassign", "--capacity", "0.50"])
    assert rc_cap == 2
    assert "error:" in capsys.readouterr().err


def test_run_offline_demo_helper_stays_under_100ms() -> None:
    report = run_offline_demo()
    assert report["elapsed_ms"] < 100.0
    assert report["execution"]["remaining_target_capacity"] == "0.50"
