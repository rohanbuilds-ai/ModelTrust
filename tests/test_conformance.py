"""Pytest verification of the 20-scenario admission conformance suite."""

from __future__ import annotations

from pathlib import Path

from modeltrust.conformance import run_conformance_suite


def test_full_admission_conformance_suite(tmp_path: Path) -> None:
    report = run_conformance_suite(tmp_path)
    assert report["total_scenarios"] == 20
    assert report["passed_scenarios"] == 20
    assert report["failed_scenarios"] == 0
    assert report["any_unauthorized_tensor_load"] is False
