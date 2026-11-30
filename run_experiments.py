from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ARTIFACTS = (
    "attack_order.csv", "curve.csv", "stages.csv", "sigma.csv",
    "initial_sigma_errors.npy", "selections.json", "partitions.json",
    "solver_audit.json", "node_labels.json", "search_errors.json",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def select_datasets(names):
    available = {p.stem.lower(): p for p in sorted((HERE / "datasets").glob("*.txt"))}
    selected = list(available) if names is None else [Path(x).stem.lower() for x in names]
    if len(set(selected)) != len(selected) or set(selected) - available.keys():
        raise ValueError("Unknown or duplicate dataset selection")
    return [available[name] for name in selected]


def source_hashes():
    paths = list(HERE.glob("*.py")) + [HERE / "requirements.txt"]
    paths += [p for folder in ("datasets", "native") for p in (HERE / folder).rglob("*") if p.is_file()]
    return {p.relative_to(HERE).as_posix(): sha256(p) for p in sorted(paths)}


def run_environment():
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["FORK_CSR_VARIANT"] = "shared"
    env["SEARCH_EVAL_VARIANT"] = "optimized"
    env["ACCEL_VARIANT"] = "combined"
    return env


def load_result(path, workers):
    result = json.loads((Path(path) / "result.json").read_text(encoding="utf-8"))
    if result.get("status") != "complete":
        raise RuntimeError(f"Incomplete result: {path}")
    config = result.get("configuration", {})
    expected = {
        "acceleration_variant": "combined",
        "global_solver": "SIMD4_unit_weights",
        "local_executor": "existing_pool_scalar",
        "search_eval_kernel": "cached_csr_structure_and_direct_scaled_values",
        "fork_shared_csr": True,
        "mp_start_method": "fork",
        "community_input": "original_csr_plus_alive_mask_direct_native",
    }
    errors = [f"configuration.{key}={config.get(key)!r}, expected {value!r}"
              for key, value in expected.items() if config.get(key) != value]
    if result.get("workers") != workers or result.get("actual_pool_counts") != [workers]:
        errors.append("worker count mismatch")
    if result.get("pool_creates") != 1 or result.get("pool_closed") is not True:
        errors.append("pool lifecycle mismatch")
    if errors:
        raise RuntimeError(f"Combined configuration check failed for {path}: {errors}")
    return result


def verify_repeated_outputs(reference_path, candidate_path):
    reference_path, candidate_path = Path(reference_path), Path(candidate_path)
    reference = json.loads((reference_path / "result.json").read_text(encoding="utf-8"))
    candidate = json.loads((candidate_path / "result.json").read_text(encoding="utf-8"))
    mismatches = [name for name in ARTIFACTS
                  if (reference_path / name).read_bytes() != (candidate_path / name).read_bytes()]
    for key in ("auc", "initial_sigma", "eigenvalue", "input_sha256",
                "graph_nodes", "graph_edges", "configuration", "packages"):
        if reference.get(key) != candidate.get(key):
            mismatches.append("result:" + key)
    if mismatches:
        raise RuntimeError(f"Repeated combined outputs differ for {candidate_path}: {mismatches}")
    return {"reference_repeat": reference_path.parent.name,
            "candidate_repeat": candidate_path.parent.name,
            "dataset": candidate_path.name, "exact": True,
            "artifacts": len(ARTIFACTS), "auc_exact": True}


def main():
    parser = argparse.ArgumentParser(description="Boundary-AS experiments with normal, uninstrumented timing.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.repeats < 1:
        parser.error("--workers and --repeats must be positive")
    selected = select_datasets(args.datasets)
    if args.dry_run:
        print(json.dumps(dict(method="Boundary-AS", datasets=[p.stem for p in selected],
                              workers=args.workers, repeats=args.repeats,
                              expected_jobs=len(selected)*args.repeats), indent=2))
        return
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    before = source_hashes()
    manifest = {
        "status": "running", "variant": "combined",
        "method": "Boundary-AS", "workers": args.workers,
        "repeats": args.repeats, "datasets": [p.stem for p in selected],
        "expected_jobs": len(selected) * args.repeats,
        "instrumentation": "none; normal fresh-child wall timing only",
        "timing": "launch through imports, input, algorithm, output, pool cleanup and child exit",
    }
    write_json(out / "manifest.json", manifest)
    rows = []
    for repeat in range(1, args.repeats + 1):
        order = selected if repeat % 2 else list(reversed(selected))
        for dataset in order:
            job = out / f"repeat_{repeat:02d}" / dataset.stem
            job.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-B", str(HERE / "run.py"),
                       "--input", str(dataset), "--outdir", str(job),
                       "--workers", str(args.workers), "--variant", "combined"]
            started = time.perf_counter()
            with (job.parent / "command.log").open("w", encoding="utf-8") as log:
                process = subprocess.run(command, cwd=HERE, env=run_environment(),
                                         stdout=log, stderr=subprocess.STDOUT, timeout=3600)
            wall = time.perf_counter() - started
            if process.returncode:
                raise RuntimeError(f"Failed {dataset.stem} repeat {repeat}; see {job.parent / 'command.log'}")
            result = load_result(job, args.workers)
            rows.append({
                "repeat": repeat, "dataset": dataset.stem,
                "end_to_end_seconds": wall,
                "algorithm_seconds": result["algorithm_seconds"],
                "run_with_cleanup_seconds": result["run_with_cleanup_seconds"],
                "sigma_search_inclusive_seconds": result["profile"].get("sigma_search_inclusive_seconds", 0.0),
                "global_search_inclusive_seconds": result["profile"].get("global_search_inclusive_seconds", 0.0),
                "local_search_inclusive_seconds": result["profile"].get("local_search_inclusive_seconds", 0.0),
                "community_boundary_selection_seconds": result["profile"].get("community_boundary_selection_seconds", 0.0),
                "lcc_update_seconds": result["profile"].get("lcc_update_seconds", 0.0),
                "final_domirank_solve_seconds": result["profile"].get("final_domirank_solve_seconds", 0.0),
                "auc": result["auc"], "workers": args.workers,
                "output_dir": str(job.relative_to(out)),
            })
            with (out / "timing_raw.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            print(
                f"finished repeat={repeat} dataset={dataset.stem} "
                f"auc={result['auc']:.6f} wall={wall:.3f}s",
                flush=True,
            )
    checks = []
    for dataset in selected:
        reference = out / "repeat_01" / dataset.stem
        for repeat in range(2, args.repeats + 1):
            checks.append(verify_repeated_outputs(
                reference, out / f"repeat_{repeat:02d}" / dataset.stem))
    if checks:
        with (out / "equivalence.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(checks[0]))
            writer.writeheader(); writer.writerows(checks)
    summaries = []
    for metric in ("end_to_end_seconds", "algorithm_seconds", "run_with_cleanup_seconds",
                   "sigma_search_inclusive_seconds", "global_search_inclusive_seconds",
                   "local_search_inclusive_seconds", "community_boundary_selection_seconds",
                   "lcc_update_seconds", "final_domirank_solve_seconds"):
        values = [float(row[metric]) for row in rows]
        summaries.append({"variant": "combined", "metric": metric, "jobs": len(values),
                          "mean_seconds": statistics.mean(values),
                          "median_seconds": statistics.median(values),
                          "min_seconds": min(values), "max_seconds": max(values)})
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    after = source_hashes()
    write_json(out / "source_hashes_before.json", before)
    write_json(out / "source_hashes_after.json", after)
    if before != after:
        raise RuntimeError("Source or dataset hashes changed during the benchmark")
    manifest.update(status="complete", completed=len(rows), source_hashes_unchanged=before == after)
    write_json(out / "manifest.json", manifest)
    write_json(out / "verification.json", {
        "status": "verified", "jobs": len(rows), "expected_jobs": len(selected) * args.repeats,
        "configuration_checks": "passed", "repeated_outputs_exact": all(x["exact"] for x in checks),
        "equivalence_pairs": len(checks), "repeated_artifact_comparisons": len(checks) * len(ARTIFACTS),
        "source_hashes_unchanged": before == after,
        "instrumentation": "none",
    })
    print("RESULTS " + str(out))


if __name__ == "__main__":
    main()
