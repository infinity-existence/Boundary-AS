"""Two independent execution changes; the algorithm module is copied unchanged."""
import os
import time
import numpy as np
import scipy.sparse as sp

UNIT_VARIANTS = {"unweighted", "combined"}
POOL_VARIANTS = {"local_pool", "combined"}


def _backend():
    import backend
    return backend


def install(b):
    variant = os.environ.get("ACCEL_VARIANT", "baseline")
    if variant not in {"baseline", "unweighted", "local_pool", "combined"}:
        raise ValueError(f"Unknown ACCEL_VARIANT: {variant}")
    b.USE_UNIT_KERNEL = variant in UNIT_VARIANTS
    b.UNIT_KERNEL_STATS = dict(batch_calls=0, candidate_calls=0, avoided_values_bytes=0,
                               fallback_batches=0, graph_checks=0)
    b.LOCAL_POOL_STATS = dict(search_calls=0, candidate_tasks=0, map_seconds=0.0,
                              worker_solver_seconds=0.0, worker_auc_seconds=0.0,
                              worker_pids=[], actual_candidate_counts=[])
    b._reference_solve_batch = b.solve_batch
    b._reference_evaluate_shared_group = b.evaluate_shared_group
    if b.USE_UNIT_KERNEL:
        b._unit_extension = b.load_extension("_domirank_unit_batch")
        b.solve_batch = solve_batch_unit
        b.evaluate_shared_group = evaluate_shared_group_unit


def solve_batch_unit(graph, sigmas, width=4, dt=.1, epsilon=1e-5,
                     maxIter=1000, checkStep=10, csr_structure=None):
    b = _backend()
    sigmas = list(sigmas)
    count = len(sigmas)
    if not count:
        return []
    valid = (isinstance(graph, (sp.csr_array, sp.csr_matrix)) and
             graph.dtype == np.dtype(np.float64) and graph.shape[0] > 0 and
             graph.shape[0] == graph.shape[1] and width in (2, 4) and count <= width and
             maxIter > 0 and checkStep > 0 and not maxIter % checkStep and
             np.isfinite(sigmas).all() and np.isfinite(dt) and
             not any(s == -1 for s in sigmas))
    unit = False
    if valid:
        cache = b.WORKER_CSR_CACHE
        if cache is not None and cache["graph"] is graph:
            if "unit_weights" not in cache:
                cache["unit_weights"] = bool(np.all(graph.data == 1.0))
                b.UNIT_KERNEL_STATS["graph_checks"] += 1
            unit = cache["unit_weights"]
        else:
            unit = bool(np.all(graph.data == 1.0))
            b.UNIT_KERNEL_STATS["graph_checks"] += 1
    if not unit:
        b.UNIT_KERNEL_STATS["fallback_batches"] += 1
        return b._reference_solve_batch(graph, sigmas, width=width, dt=dt,
            epsilon=epsilon, maxIter=maxIter, checkStep=checkStep, csr_structure=csr_structure)
    n = graph.shape[0]
    if csr_structure is None:
        ptr = np.ascontiguousarray(graph.indptr, dtype=np.int64)
        idx = np.ascontiguousarray(graph.indices, dtype=np.int64)
    else:
        ptr, idx = csr_structure
        if (ptr.dtype != np.dtype(np.int64) or idx.dtype != np.dtype(np.int64) or
            not ptr.flags.c_contiguous or not idx.flags.c_contiguous or
            ptr.size != n + 1 or idx.size != graph.nnz or ptr[-1] != graph.nnz):
            raise ValueError("Invalid cached int64 CSR structure")
    lanes = np.zeros(width, dtype=np.float64)
    lanes[:count] = [float(s) for s in sigmas]
    psi = np.ones((n, width), dtype=np.float64) / n
    boundary = epsilon * n * np.float64(dt)
    if np.asarray(boundary).dtype != np.dtype(np.float64):
        b.UNIT_KERNEL_STATS["fallback_batches"] += 1
        return b._reference_solve_batch(graph, sigmas, width=width, dt=dt,
            epsilon=epsilon, maxIter=maxIter, checkStep=checkStep, csr_structure=csr_structure)
    info = getattr(b._unit_extension, "iterate" + str(width))(
        ptr, idx, lanes, psi, count, int(maxIter), int(checkStep), float(dt), float(boundary))
    b.UNIT_KERNEL_STATS["batch_calls"] += 1
    b.UNIT_KERNEL_STATS["candidate_calls"] += count
    b.UNIT_KERNEL_STATS["avoided_values_bytes"] += int(graph.nnz) * width * 8
    return [(bool(flag), psi[:, lane].copy(),
             dict(native_used=True, iterations=it, checks=checks, reason=reason))
            for lane, (flag, it, checks, reason) in enumerate(info)]


def evaluate_shared_group_unit(payload):
    b = _backend()
    before = dict(b.UNIT_KERNEL_STATS)
    rows, pid, built, seconds = b._reference_evaluate_shared_group(payload)
    delta = {key: b.UNIT_KERNEL_STATS[key] - before[key] for key in before}
    # Parent collection ignores telemetry when constructing the original audit.
    rows[0] = (*rows[0], delta)
    return rows, pid, built, seconds


def evaluate_local_candidate(payload):
    b = _backend()
    n, nnz, epoch, index, sigma, opts, sampling, alive_mask = payload
    graph, _, _, _ = b._worker_graph(n, nnz, epoch)
    diag = {}
    start = time.perf_counter()
    flag, scores = b.scalar_domirank(graph, False, sigma=sigma, diagnostics=diag, **opts)
    solver_seconds = time.perf_counter() - start
    start = time.perf_counter()
    error = b.alive_attack_auc(graph, alive_mask, scores, sampling) if flag else np.inf
    auc_seconds = time.perf_counter() - start
    audit = dict(**b.fingerprint(flag, scores), diagnostic=diag)
    return index, error, audit, os.getpid(), solver_seconds, auc_seconds


def local_sigma_search_parallel(G_adj, alive_mask, previous_sigma, analytical=False,
        local_window=.3, iterationNo=15, dt=.1, epsilon=1e-5,
        maxIter=1000, checkStep=10, sampling=1):
    b = _backend()
    from algorithm import find_eigenvalue
    if analytical:
        raise ValueError("The production experiment uses numerical DomiRank")
    if G_adj.nnz == 0:
        return float(previous_sigma), np.array([np.inf], dtype=np.float64)
    # Keep eigenvalue calculation in the parent, in the original call order.
    lambda_min = find_eigenvalue(G_adj)
    if lambda_min >= 0:
        return float(previous_sigma), np.array([np.inf], dtype=np.float64)
    sigma_upper = -0.999999 / lambda_min
    low = max(1e-6, previous_sigma * (1.0 - local_window))
    high = min(sigma_upper, previous_sigma * (1.0 + local_window))
    if high <= low:
        low = max(1e-6, min(previous_sigma, sigma_upper * .5))
        high = sigma_upper
    if high <= low:
        return float(min(previous_sigma, sigma_upper)), np.array([np.inf], dtype=np.float64)
    candidates = np.linspace(low, high, max(2, int(iterationNo)))
    if b.POOL is None:
        raise RuntimeError("Local candidates must reuse the active global-search pool")
    opts = dict(dt=dt, epsilon=epsilon, maxIter=maxIter, checkStep=checkStep)
    n, nnz, epoch = b._publish_csr(G_adj)
    mask = np.asarray(alive_mask, dtype=bool)
    tasks = [(n, nnz, epoch, i, float(sigma), opts, int(sampling), mask)
             for i, sigma in enumerate(candidates)]
    start = time.perf_counter()
    rows = b.POOL.map(evaluate_local_candidate, tasks, chunksize=1)
    stats = b.LOCAL_POOL_STATS
    stats["map_seconds"] += time.perf_counter() - start
    if [r[0] for r in rows] != list(range(len(candidates))):
        raise RuntimeError("Local candidates are incomplete or out of original index order")
    errors = np.asarray([r[1] for r in rows], dtype=np.float64)
    # Reconstruct the original serial audit order before the unchanged final solve.
    b.AUDIT["local"].extend(r[2] for r in rows)
    stats["search_calls"] += 1
    stats["candidate_tasks"] += len(candidates)
    stats["actual_candidate_counts"].append(len(candidates))
    stats["worker_pids"] = sorted(set(stats["worker_pids"]) | {r[3] for r in rows})
    stats["worker_solver_seconds"] += sum(r[4] for r in rows)
    stats["worker_auc_seconds"] += sum(r[5] for r in rows)
    if not np.isfinite(errors).any():
        return float(previous_sigma), errors
    best_idx = np.where(errors == np.nanmin(errors))[0][-1]
    return float(candidates[best_idx]), errors
