"""Run ModelTrust M2 admission conformance suite and emit machine-readable JSON."""

from __future__ import annotations

import json
import platform
import tempfile
from pathlib import Path

from modeltrust.conformance import run_conformance_suite


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = platform.system().lower()
    out_path = out_dir / f"conformance_{tag}.json"

    with tempfile.TemporaryDirectory(prefix="mt-conformance-") as td:
        report = run_conformance_suite(Path(td))

    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Conformance ({tag}): {report['passed_scenarios']}/{report['total_scenarios']} passed -> "
        f"{out_path}"
    )
    if report["failed_scenarios"] != 0 or report["any_unauthorized_tensor_load"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
