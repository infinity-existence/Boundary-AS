"""Runtime configuration, sigma-search audit records and result metadata."""
import importlib
import os
import sys
import time

VARIANTS = ("baseline", "unweighted", "local_pool", "combined")
SEARCH_AUDIT = {"global": [], "local": []}
SEARCH_TIMING = {"global_seconds": 0.0, "local_seconds": 0.0}
COMMON_CONFIGURATION = dict(global_sigma_candidates=100, local_sigma_candidates=15,
    boundary_strategy="boundary_only", recompute_fraction=.05, record_fraction=.01,
    community="CNM_greedy", mp_start_method="fork", fork_shared_csr=True)


def configure(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if "algorithm" in sys.modules:
        raise RuntimeError("Each job must use a fresh interpreter; algorithm was already imported")
    os.environ["ACCEL_VARIANT"] = variant
    os.environ["FORK_CSR_VARIANT"] = "shared"
    os.environ["SEARCH_EVAL_VARIANT"] = "optimized"
    if variant == "baseline":
        b = importlib.import_module("backend_reference")
    else:
        b = importlib.import_module("backend")
    sys.modules["backend"] = b
    algo = importlib.import_module("algorithm")
    original_global = algo.optimal_sigma_safe
    original_local = algo.local_sigma_search
    if variant in ("local_pool", "combined"):
        from backend_optimizations import local_sigma_search_parallel
        selected_local = local_sigma_search_parallel
    else:
        selected_local = original_local

    def observe(kind, function, args, kwargs):
        import numpy as np
        start = time.perf_counter()
        sigma, errors = function(*args, **kwargs)
        SEARCH_TIMING[kind + "_seconds"] += time.perf_counter() - start
        array = np.asarray(errors, dtype=np.float64)
        SEARCH_AUDIT[kind].append(dict(selected_sigma_hex=float(sigma).hex(),
            error_count=int(array.size), errors_float64_hex=array.tobytes().hex()))
        return sigma, errors

    def global_search(*args, **kwargs):
        return observe("global", original_global, args, kwargs)

    def local_search(*args, **kwargs):
        return observe("local", selected_local, args, kwargs)

    algo.optimal_sigma_safe = global_search
    algo.local_sigma_search = local_search
    return b, algo


def finish_result(result, b, variant):
    result["variant"] = variant
    result["unit_kernel_stats"] = getattr(b, "UNIT_KERNEL_STATS", {})
    result["local_pool_stats"] = getattr(b, "LOCAL_POOL_STATS", {})
    result["profile"]["global_search_inclusive_seconds"] = SEARCH_TIMING["global_seconds"]
    result["profile"]["local_search_inclusive_seconds"] = SEARCH_TIMING["local_seconds"]
    result["configuration"].update(COMMON_CONFIGURATION)
    result["configuration"].update(acceleration_variant=variant,
        global_solver="SIMD4_unit_weights" if variant in ("unweighted", "combined") else "SIMD4",
        local_solver="single_sigma_native",
        local_executor="existing_pool_scalar" if variant in ("local_pool", "combined") else "serial_parent",
        search_eval_kernel="cached_csr_structure_and_direct_scaled_values",
        local_mask_transport="small boolean mask per task" if variant in ("local_pool", "combined") else "parent",
        mp_start_method="fork")
