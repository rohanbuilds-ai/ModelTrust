"""Lightweight M2 benchmark comparing ModelTrust verified loading vs ordinary SafeTensors."""

from __future__ import annotations

import json
import platform
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as safetensors_load_file
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.admission import evaluate_and_admit, revalidate_receipt
from modeltrust.crypto import generate_ed25519_keypair
from modeltrust.evidence import BuiltinSafeTensorsScanner, ModelAuditAdapter
from modeltrust.loader import load_verified_safetensors_numpy
from modeltrust.manifest import build_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits, LoaderRestrictions
from modeltrust.trust import KeyRecord, TrustState


def _measure(fn: Callable[[], Any], *, reps: int, warmup: int = 1) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    peak_kib_samples: list[float] = []
    for _ in range(reps):
        tracemalloc.start()
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        samples_ms.append(round(elapsed_ms, 3))
        peak_kib_samples.append(round(peak / 1024.0, 2))
    ordered = sorted(samples_ms)
    q_idx = len(ordered) // 4
    iqr = ordered[-1 - q_idx] - ordered[q_idx] if len(ordered) >= 4 else max(ordered) - min(ordered)
    return {
        "repetitions": reps,
        "samples_ms": samples_ms,
        "median_ms": round(statistics.median(samples_ms), 3),
        "iqr_ms": round(iqr, 3),
        "min_ms": round(min(samples_ms), 3),
        "max_ms": round(max(samples_ms), 3),
        "peak_traced_kib_median": round(statistics.median(peak_kib_samples), 2),
    }


def _create_synthetic_package(
    pkg_dir: Path,
    *,
    num_shards: int,
    floats_per_shard: int,
) -> list[Path]:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    weight_map: dict[str, str] = {}
    shard_paths: list[Path] = []
    total_size = 0
    for idx in range(num_shards):
        name = f"model-{idx + 1:05d}-of-{num_shards:05d}.safetensors"
        tname = f"layer_{idx}.weight"
        arr = rng.standard_normal(floats_per_shard).astype(np.float32)
        data = safetensors_save_bytes({tname: arr})
        p = pkg_dir / name
        p.write_bytes(data)
        shard_paths.append(p)
        weight_map[tname] = name
        total_size += len(data)
    (pkg_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    (pkg_dir / "config.json").write_text(
        json.dumps({"architectures": ["BenchTiny"], "num_shards": num_shards}),
        encoding="utf-8",
    )
    return shard_paths


def run_benchmark() -> dict[str, Any]:
    now = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)
    iss_kid, iss_priv, iss_pub = generate_ed25519_keypair()
    trust_state = TrustState(
        state_version=1,
        revocation_epoch=0,
        trusted_issuers=(
            KeyRecord(
                key_id=iss_kid,
                role="issuer",
                owner_id="bench-issuer",
                public_key_pem=iss_pub,
                active=True,
                not_before=now - timedelta(hours=1),
                not_after=now + timedelta(days=30),
            ),
        ),
    )
    policy = AdmissionPolicy(
        policy_id="bench-policy",
        policy_revision=1,
        required_scanners=("modeltrust-safetensors-static",),
        artifact_limits=ArtifactLimits(
            max_files=32, max_file_bytes=32 * 1024 * 1024, max_total_bytes=64 * 1024 * 1024
        ),
        loader_restrictions=LoaderRestrictions(
            max_snapshot_bytes=64 * 1024 * 1024, max_tensors=1024
        ),
    )
    builtin_scanner = BuiltinSafeTensorsScanner()
    modelaudit_scanner = ModelAuditAdapter()

    # ~16 KiB (1 shard), ~1 MiB (2 shards), ~8 MiB (4 shards)
    workloads = [
        ("tiny_16kib_1shard", 1, 4_000, 7, 3),
        ("small_1mib_2shards", 2, 131_072, 7, 3),
        ("medium_8mib_4shards", 4, 524_288, 5, 3),
    ]

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="mt-bench-") as td:
        base = Path(td)
        for label, shards, floats_per_shard, reps, ma_reps in workloads:
            pkg_dir = base / label
            shard_paths = _create_synthetic_package(
                pkg_dir, num_shards=shards, floats_per_shard=floats_per_shard
            )
            manifest = build_manifest(pkg_dir, limits=policy.artifact_limits)
            ev = builtin_scanner.scan(
                pkg_dir, manifest, limits=policy.artifact_limits, now=now
            )
            admit_dec = evaluate_and_admit(
                artifact_dir=pkg_dir,
                manifest=manifest,
                policy=policy,
                trust_state=trust_state,
                evidence=(ev,),
                issuer_id="bench-issuer",
                issuer_key_id=iss_kid,
                issuer_private_pem=iss_priv,
                now=now,
            )
            receipt = admit_dec.receipt
            assert receipt is not None

            def _bench_manifest(d: Path = pkg_dir) -> Any:
                return build_manifest(d, limits=policy.artifact_limits)

            def _bench_scan_builtin(d: Path = pkg_dir, m: Any = manifest) -> Any:
                return builtin_scanner.scan(d, m, limits=policy.artifact_limits, now=now)

            def _bench_scan_modelaudit(d: Path = pkg_dir, m: Any = manifest) -> Any:
                return modelaudit_scanner.scan(d, m, limits=policy.artifact_limits, now=now)

            def _bench_issue(d: Path = pkg_dir, m: Any = manifest, e: Any = ev) -> Any:
                return evaluate_and_admit(
                    artifact_dir=d,
                    manifest=m,
                    policy=policy,
                    trust_state=trust_state,
                    evidence=(e,),
                    issuer_id="bench-issuer",
                    issuer_key_id=iss_kid,
                    issuer_private_pem=iss_priv,
                    now=now,
                )

            def _bench_verify(m: Any = manifest, r: Any = receipt) -> Any:
                return revalidate_receipt(
                    receipt=r, manifest=m, policy=policy, trust_state=trust_state, now=now
                )

            def _bench_verified_load(d: Path = pkg_dir, m: Any = manifest, r: Any = receipt) -> Any:
                return load_verified_safetensors_numpy(
                    artifact_dir=d,
                    manifest=m,
                    receipt=r,
                    policy=policy,
                    trust_state=trust_state,
                    now=now,
                )

            def _ordinary_load(paths: list[Path] = shard_paths) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for sp in paths:
                    out.update(safetensors_load_file(sp))
                return out

            m_manifest = _measure(_bench_manifest, reps=reps)
            m_scan_builtin = _measure(_bench_scan_builtin, reps=reps)
            m_scan_modelaudit = _measure(_bench_scan_modelaudit, reps=ma_reps, warmup=1)
            m_issue = _measure(_bench_issue, reps=reps)
            m_verify = _measure(_bench_verify, reps=reps)
            m_verified_load = _measure(_bench_verified_load, reps=reps)
            m_ordinary_load = _measure(_ordinary_load, reps=reps)
            added_ms = round(
                m_verified_load["median_ms"] - m_ordinary_load["median_ms"],
                3,
            )

            results.append(
                {
                    "workload": label,
                    "shards": shards,
                    "file_count": manifest.file_count,
                    "total_bytes": manifest.total_bytes,
                    "manifest_generation": m_manifest,
                    "scan_builtin": m_scan_builtin,
                    "scan_modelaudit_subprocess": m_scan_modelaudit,
                    "receipt_issuance": m_issue,
                    "receipt_verification": m_verify,
                    "verified_snapshot_load": m_verified_load,
                    "ordinary_safetensors_load": m_ordinary_load,
                    "additional_load_cost_ms": added_ms,
                }
            )

    return {
        "benchmark": "modeltrust-m2-lightweight",
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "memory_measurement_note": (
            "peak_traced_kib_median tracks Python heap allocations via tracemalloc; "
            "ModelAudit runs in a separate subprocess whose peak RSS is external to tracemalloc."
        ),
        "workloads": results,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = platform.system().lower()
    out_path = out_dir / f"benchmark_{tag}.json"
    report = run_benchmark()
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Benchmark ({tag}) written to {out_path}")
    for wl in report["workloads"]:
        print(
            f"  {wl['workload']} ({wl['total_bytes']} B): "
            f"ordinary={wl['ordinary_safetensors_load']['median_ms']}ms, "
            f"verified_load={wl['verified_snapshot_load']['median_ms']}ms, "
            f"delta=+{wl['additional_load_cost_ms']}ms, "
            f"modelaudit={wl['scan_modelaudit_subprocess']['median_ms']}ms"
        )


if __name__ == "__main__":
    main()
