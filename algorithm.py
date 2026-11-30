"""Original Boundary-AS three-stage rules, with native kernels from backend.py."""
import time
import numpy as np
import scipy as sp
import networkx as nx
import pandas as pd
from backend import domirank, optimal_sigma_safe, alive_attack_auc, greedy_communities, greedy_communities_csr

def format_duration(seconds):
    if not np.isfinite(seconds):
        return "?"

    seconds = max(0, int(round(float(seconds))))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes > 0:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"

def curve_auc(x, y):
    return float(np.trapezoid(y, x))

def relabel_nodes(G, yield_map=False):
    if yield_map:
        nodes = dict(zip(range(len(G)), G.nodes()))
        G = nx.relabel_nodes(G, dict(zip(G.nodes(), range(len(G)))))
        return G, nodes
    else:
        G = nx.relabel_nodes(G, dict(zip(G.nodes(), range(len(G)))))
        return G

def get_component_size(G, strong=False):
    if isinstance(G, nx.classes.graph.Graph):
        if nx.is_directed(G):
            if strong:
                GMask = max(nx.strongly_connected_components(G), key=len)
            else:
                GMask = max(nx.weakly_connected_components(G), key=len)
        else:
            GMask = max(nx.connected_components(G), key=len)
        return len(GMask)
    elif sp.sparse.issparse(G) or isinstance(G, (sp.sparse.csr_array, sp.sparse.csr_matrix)):
        connection_type = 'strong' if strong else 'weak'
        noComponent, labelsComponent = sp.sparse.csgraph.connected_components(G, directed=True, connection=connection_type, return_labels=True)
        return np.bincount(labelsComponent).max()
    else:
        raise TypeError('You must input a networkx.Graph Data-Type or scipy.sparse matrix')

def remove_node(G, removedNode):
    if isinstance(G, nx.classes.graph.Graph):
        if isinstance(removedNode, int):
            G.remove_node(removedNode)
        else:
            for node in removedNode:
                G.remove_node(node)
        return G
    elif sp.sparse.issparse(G) or isinstance(G, (sp.sparse.csr_array, sp.sparse.csr_matrix)):
        n = G.shape[0]
        if isinstance(removedNode, int):
            removed = [removedNode]
        else:
            removed = list(removedNode)
        mask = sp.sparse.identity(n, format='csr', dtype=G.dtype)
        for r in removed:
            mask[r, r] = 0
        return mask @ G @ mask
    else:
        raise TypeError('You must input a networkx.Graph Data-Type or scipy.sparse matrix')

def generate_attack(centrality, node_map=False):
    if node_map is False:
        node_map = list(range(len(centrality)))
    else:
        if isinstance(node_map, dict):
            node_map = list(node_map.values())
        else:
            node_map = list(node_map)
    zipped = dict(zip(node_map, centrality))
    attackStrategy = sorted(zipped, reverse=True, key=zipped.get)
    return attackStrategy

def find_eigenvalue(G):
    if isinstance(G, nx.classes.graph.Graph):
        G = nx.to_scipy_sparse_array(G)
    else:
        G = G
    eigval = sp.sparse.linalg.eigs(G, k=1, which="SR")[0][0]
    return eigval.real
def resolve_chunk_size(n, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    return max(1, int(np.ceil(n * fraction)))

def choose_alive_nodes_from_scores(scores, alive_mask, count):
    score_arr = np.asarray(scores, dtype=np.float64).copy()
    score_arr[~np.isfinite(score_arr)] = -np.inf
    score_arr[~alive_mask] = -np.inf
    order = np.argsort(-score_arr)
    chosen = [int(node) for node in order if alive_mask[node]][:count]
    if len(chosen) < count:
        chosen_set = set(chosen)
        fallback = [int(node) for node in np.flatnonzero(alive_mask) if int(node) not in chosen_set]
        chosen.extend(fallback[: count - len(chosen)])
    return chosen
adaptive_choose_alive_nodes = choose_alive_nodes_from_scores

def domirank_with_backoff(
    G_adj,
    sigma,
    analytical=False,
    dt=0.1,
    epsilon=1e-5,
    maxIter=1000,
    checkStep=10,
    max_attempts=5,
    shrink=0.9,
):
    sigma_current = float(sigma)
    attempted_sigma = sigma_current
    psi = None
    for attempt in range(1, max_attempts + 1):
        attempted_sigma = sigma_current
        converged, psi = domirank(
            G_adj,
            analytical=analytical,
            sigma=sigma_current,
            dt=dt,
            epsilon=epsilon,
            maxIter=maxIter,
            checkStep=checkStep,
        )
        if converged:
            return True, sigma_current, psi, attempt
        sigma_current = max(1e-6, sigma_current * shrink)
    return False, attempted_sigma, psi, max_attempts

def local_sigma_search(
    G_adj,
    alive_mask,
    previous_sigma,
    analytical=False,
    local_window=0.3,
    iterationNo=15,
    dt=0.1,
    epsilon=1e-5,
    maxIter=1000,
    checkStep=10,
    sampling=1,
):
    if G_adj.nnz == 0:
        return float(previous_sigma), np.array([np.inf], dtype=np.float64)

    lambda_min = find_eigenvalue(G_adj)
    if lambda_min >= 0:
        return float(previous_sigma), np.array([np.inf], dtype=np.float64)

    sigma_upper = -0.999999 / lambda_min
    low = max(1e-6, previous_sigma * (1.0 - local_window))
    high = min(sigma_upper, previous_sigma * (1.0 + local_window))
    if high <= low:
        low = max(1e-6, min(previous_sigma, sigma_upper * 0.5))
        high = sigma_upper
    if high <= low:
        return float(min(previous_sigma, sigma_upper)), np.array([np.inf], dtype=np.float64)

    candidates = np.linspace(low, high, max(2, int(iterationNo)))
    errors = np.empty(candidates.size, dtype=np.float64)

    for idx, sigma_value in enumerate(candidates):
        converged, psi = domirank(
            G_adj,
            analytical=analytical,
            sigma=float(sigma_value),
            dt=dt,
            epsilon=epsilon,
            maxIter=maxIter,
            checkStep=checkStep,
        )
        if not converged:
            errors[idx] = np.inf
            continue
        errors[idx] = alive_attack_auc(G_adj, alive_mask, psi, sampling=sampling)

    if not np.isfinite(errors).any():
        return float(previous_sigma), errors
    best_idx = np.where(errors == np.nanmin(errors))[0][-1]
    return float(candidates[best_idx]), errors
def choose_alive_nodes_from_scores(scores, alive_mask, count, candidate_mask=None):
    score_arr = np.asarray(scores, dtype=np.float64).copy()
    score_arr[~np.isfinite(score_arr)] = -np.inf
    score_arr[~alive_mask] = -np.inf
    if candidate_mask is not None:
        score_arr[~candidate_mask] = -np.inf

    order = np.argsort(-score_arr)
    chosen = [int(node) for node in order if alive_mask[node] and np.isfinite(score_arr[node])][:count]
    if len(chosen) < count:
        chosen_set = set(chosen)
        fallback_scores = np.asarray(scores, dtype=np.float64).copy()
        fallback_scores[~np.isfinite(fallback_scores)] = -np.inf
        fallback_scores[~alive_mask] = -np.inf
        fallback_order = np.argsort(-fallback_scores)
        for node in fallback_order:
            node = int(node)
            if alive_mask[node] and node not in chosen_set:
                chosen.append(node)
                if len(chosen) >= count:
                    break
    return chosen

def choose_boundary_strategy_nodes(
    scores,
    alive_mask,
    count,
    boundary_mask,
    strategy="boundary_priority",
    quota=0.5,
):
    if boundary_mask is None or not boundary_mask.any() or strategy == "union":
        chosen = choose_alive_nodes_from_scores(scores, alive_mask, count, candidate_mask=boundary_mask)
        return chosen, 0, len(chosen)

    if strategy == "boundary_only":
        chosen = choose_alive_nodes_from_scores(scores, alive_mask, count, candidate_mask=boundary_mask)
        boundary_count = int(sum(bool(boundary_mask[node]) for node in chosen))
        return chosen, boundary_count, len(chosen) - boundary_count

    if strategy == "boundary_quota":
        boundary_take = min(count, max(1, int(np.ceil(count * quota))))
        boundary_chosen = choose_alive_nodes_from_scores(scores, alive_mask, boundary_take, candidate_mask=boundary_mask)
        chosen = list(boundary_chosen)
        chosen_set = set(chosen)
        if len(chosen) < count:
            fallback_scores = np.asarray(scores, dtype=np.float64).copy()
            fallback_scores[~np.isfinite(fallback_scores)] = -np.inf
            fallback_scores[~alive_mask] = -np.inf
            for node in np.argsort(-fallback_scores):
                node = int(node)
                if alive_mask[node] and node not in chosen_set:
                    chosen.append(node)
                    chosen_set.add(node)
                    if len(chosen) >= count:
                        break
        boundary_count = int(sum(bool(boundary_mask[node]) for node in chosen))
        return chosen, boundary_count, len(chosen) - boundary_count

    if strategy != "boundary_priority":
        raise ValueError("boundary_strategy must be one of: union, boundary_only, boundary_priority, boundary_quota")

    boundary_chosen = choose_alive_nodes_from_scores(scores, alive_mask, count, candidate_mask=boundary_mask)
    chosen = list(boundary_chosen)
    chosen_set = set(chosen)
    if len(chosen) < count:
        fallback_scores = np.asarray(scores, dtype=np.float64).copy()
        fallback_scores[~np.isfinite(fallback_scores)] = -np.inf
        fallback_scores[~alive_mask] = -np.inf
        for node in np.argsort(-fallback_scores):
            node = int(node)
            if alive_mask[node] and node not in chosen_set:
                chosen.append(node)
                chosen_set.add(node)
                if len(chosen) >= count:
                    break
    boundary_count = int(sum(bool(boundary_mask[node]) for node in chosen))
    return chosen, boundary_count, len(chosen) - boundary_count

def alive_nodes_to_graph(G_base, alive_mask):
    alive_nodes = [int(node) for node in np.flatnonzero(alive_mask)]
    return G_base.subgraph(alive_nodes).copy()

def community_boundary_scores(G_work, communities):
    node_to_comm = {}
    for idx, community in enumerate(communities):
        for node in community:
            node_to_comm[int(node)] = idx

    external = {}
    total = {}
    internal = {}
    boundary_nodes = set()
    for node in G_work.nodes():
        node = int(node)
        deg = G_work.degree(node)
        indeg = 0
        cid = node_to_comm.get(node)
        for nbr in G_work.neighbors(node):
            if node_to_comm.get(int(nbr)) == cid:
                indeg += 1
        outdeg = deg - indeg
        external[node] = outdeg
        total[node] = deg
        internal[node] = indeg
        if outdeg > 0:
            boundary_nodes.add(node)
    return boundary_nodes, external, total, internal

def community_boundary_scores_csr(adjacency, alive_mask, communities):
    node_to_comm={}
    for idx,community in enumerate(communities):
        for node in community:
            node_to_comm[int(node)]=idx
    graph=sp.sparse.csr_array(adjacency,copy=False)
    alive_nodes=np.flatnonzero(alive_mask)
    external={}; total={}; internal={}; boundary_nodes=set()
    for node in alive_nodes:
        node=int(node)
        nbrs=graph.indices[graph.indptr[node]:graph.indptr[node+1]]
        nbrs=nbrs[np.asarray(alive_mask[nbrs],dtype=bool)]
        cid=node_to_comm.get(node)
        indeg=sum(node_to_comm.get(int(nbr))==cid for nbr in nbrs)
        deg=int(nbrs.size); outdeg=deg-indeg
        external[node]=outdeg; total[node]=deg; internal[node]=indeg
        if outdeg>0:
            boundary_nodes.add(node)
    return boundary_nodes, external, total, internal

def top_nodes_by_dict(scores, count):
    return [node for node, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:count]]

def build_boundary_candidate_mask(
    G_base,
    alive_mask,
    psi,
    take,
    adjacency=None,
    community_algorithm="greedy",
    boundary_candidate_fraction=0.3,
    domirank_candidate_fraction=0.3,
    min_candidate_multiplier=2.0,
):
    n = alive_mask.size
    G_work = None if adjacency is not None else alive_nodes_to_graph(G_base, alive_mask)
    boundary_mask = np.zeros(n, dtype=bool)
    union_mask = np.zeros(n, dtype=bool)
    alive_nodes = np.flatnonzero(alive_mask)
    if alive_nodes.size == 0:
        return boundary_mask, union_mask, {}
    if adjacency is None:
        communities = detect_communities(G_work, community_algorithm)
        boundary_nodes, external, total, internal = community_boundary_scores(G_work, communities)
        work_nodes = G_work.number_of_nodes()
        alive_iter = G_work.nodes()
    else:
        communities = detect_communities_csr(adjacency, alive_mask, community_algorithm)
        boundary_nodes, external, total, internal = community_boundary_scores_csr(adjacency, alive_mask, communities)
        work_nodes = int(alive_nodes.size)
        alive_iter = alive_nodes

    min_candidates = max(take, int(np.ceil(take * min_candidate_multiplier)))
    boundary_limit = max(min_candidates, int(np.ceil(work_nodes * boundary_candidate_fraction)))
    domirank_limit = max(min_candidates, int(np.ceil(work_nodes * domirank_candidate_fraction)))

    boundary_rank_scores = {
        node: (external.get(node, 0), total.get(node, 0), internal.get(node, 0))
        for node in boundary_nodes
    }
    boundary_ranked = [
        node
        for node, _ in sorted(boundary_rank_scores.items(), key=lambda item: item[1], reverse=True)[:boundary_limit]
    ]

    alive_scores = {int(node): float(psi[int(node)]) for node in alive_iter}
    domirank_ranked = top_nodes_by_dict(alive_scores, domirank_limit)

    for node in set(boundary_ranked) | set(domirank_ranked):
        union_mask[int(node)] = True
    for node in boundary_ranked:
        boundary_mask[int(node)] = True

    stats = {
        "num_communities": len(communities),
        "boundary_nodes": len(boundary_nodes),
        "candidate_nodes": int(union_mask.sum()),
        "boundary_candidate_nodes": int(boundary_mask.sum()),
        "boundary_limit": boundary_limit,
        "domirank_limit": domirank_limit,
    }
    return boundary_mask, union_mask, stats

def dynamic_domirank_adaptive_stage_boundary_curve(
    G_adj,
    G_base,
    analytical=False,
    recompute_fraction=0.05,
    record_fraction=0.01,
    initial_sigma=None,
    initial_lambda=None,
    sigma_iterationNo=100,
    local_iterationNo=15,
    local_window=0.3,
    velocity_threshold=0.02,
    patience=2,
    late_lcc_threshold=0.15,
    stage1_min_chunks=1,
    stage1_max_fraction=0.2,
    community_algorithm="greedy",
    boundary_stage=2,
    max_stage=3,
    boundary_strategy="boundary_priority",
    boundary_candidate_fraction=0.3,
    domirank_candidate_fraction=0.3,
    boundary_quota=0.5,
    min_candidate_multiplier=2.0,
    verbose=False,
    dt=0.1,
    epsilon=1e-5,
    maxIter=1000,
    checkStep=10,
    profile=None,
    first_global_result=None,
):
    n = G_adj.shape[0]
    if n < 2:
        return np.array([0.0]), np.array([1.0]), pd.DataFrame(), pd.DataFrame()

    G_work = G_adj.copy()
    chunk_size = resolve_chunk_size(n, recompute_fraction)
    record_step = resolve_chunk_size(n, record_fraction)
    initial_lcc = get_component_size(G_work)
    alive_mask = np.ones(n, dtype=bool)

    removed = 0
    x_vals = [0.0]
    y_vals = [1.0]
    stage = 1
    low_velocity_count = 0
    chunk_idx = 0
    previous_y = 1.0
    stage_log = []
    sigma_log = []

    if initial_sigma is None:
        profile_start = time.perf_counter() if profile is not None else None
        initial_sigma, _ = optimal_sigma_safe(
            G_work,
            analytical=analytical,
            iterationNo=sigma_iterationNo,
            dt=dt,
            epsilon=epsilon,
            maxIter=maxIter,
            checkStep=checkStep,
            sampling=record_step,
        )
        if profile is not None:
            profile["initial_sigma_search_seconds"] = profile.get("initial_sigma_search_seconds", 0.0) + time.perf_counter() - profile_start
    if initial_lambda is None:
        initial_lambda = find_eigenvalue(G_work)
    previous_sigma = float(initial_sigma)

    while removed < n - 1:
        chunk_idx += 1
        take = min(chunk_size, (n - 1) - removed)
        candidate_stats = {}
        selected_boundary_count = 0
        selected_fallback_count = 0

        if G_work.nnz == 0:
            sigma_stage = previous_sigma
            sigma_mode = "empty"
            sigma_errors = np.array([], dtype=np.float64)
            chosen = np.flatnonzero(alive_mask)[:take].astype(int).tolist()
            converged = True
            backoff_attempts = 0
        else:
            sigma_start = time.perf_counter() if profile is not None else None
            if stage == 1:
                sigma_stage, sigma_errors = optimal_sigma_safe(
                    G_work,
                    analytical=analytical,
                    iterationNo=sigma_iterationNo,
                    dt=dt,
                    epsilon=epsilon,
                    maxIter=maxIter,
                    checkStep=checkStep,
                    sampling=record_step,
                )
                sigma_mode = "global_opt"
                if chunk_idx == 1 and first_global_result is not None:
                    first_global_result.update(
                        sigma=float(sigma_stage), errors=sigma_errors.copy()
                    )
            elif stage == 2:
                sigma_stage, sigma_errors = local_sigma_search(
                    G_work,
                    alive_mask,
                    previous_sigma=previous_sigma,
                    analytical=analytical,
                    local_window=local_window,
                    iterationNo=local_iterationNo,
                    dt=dt,
                    epsilon=epsilon,
                    maxIter=maxIter,
                    checkStep=checkStep,
                    sampling=record_step,
                )
                sigma_mode = "local_opt_boundary"
            else:
                sigma_stage = previous_sigma
                sigma_errors = np.array([], dtype=np.float64)
                sigma_mode = "fixed"
            if profile is not None and sigma_start is not None:
                profile["sigma_search_inclusive_seconds"] = profile.get("sigma_search_inclusive_seconds", 0.0) + time.perf_counter() - sigma_start

            previous_sigma = float(sigma_stage)
            domirank_start = time.perf_counter() if profile is not None else None
            converged, sigma_stage, psi, backoff_attempts = domirank_with_backoff(
                G_work,
                sigma=float(sigma_stage),
                analytical=analytical,
                dt=dt,
                epsilon=epsilon,
                maxIter=maxIter,
                checkStep=checkStep,
            )
            if profile is not None and domirank_start is not None:
                profile["final_domirank_solve_seconds"] = profile.get("final_domirank_solve_seconds", 0.0) + time.perf_counter() - domirank_start
            previous_sigma = float(sigma_stage)
            if not converged and psi is None:
                chosen = np.flatnonzero(alive_mask)[:take].astype(int).tolist()
            else:
                candidate_mask = None
                if stage == boundary_stage:
                    boundary_start = time.perf_counter() if profile is not None else None
                    boundary_mask, union_mask, candidate_stats = build_boundary_candidate_mask(
                        G_base,
                        alive_mask,
                        psi,
                        take,
                        adjacency=G_adj,
                        community_algorithm=community_algorithm,
                        boundary_candidate_fraction=boundary_candidate_fraction,
                        domirank_candidate_fraction=domirank_candidate_fraction,
                        min_candidate_multiplier=min_candidate_multiplier,
                    )
                    if profile is not None and boundary_start is not None:
                        profile["community_boundary_selection_seconds"] = profile.get("community_boundary_selection_seconds", 0.0) + time.perf_counter() - boundary_start
                    if boundary_strategy == "union":
                        candidate_mask = union_mask
                        chosen = choose_alive_nodes_from_scores(psi, alive_mask, take, candidate_mask=candidate_mask)
                        selected_boundary_count = int(sum(bool(boundary_mask[node]) for node in chosen))
                        selected_fallback_count = len(chosen) - selected_boundary_count
                    else:
                        chosen, selected_boundary_count, selected_fallback_count = choose_boundary_strategy_nodes(
                            psi,
                            alive_mask,
                            take,
                            boundary_mask,
                            strategy=boundary_strategy,
                            quota=boundary_quota,
                        )
                else:
                    chosen = choose_alive_nodes_from_scores(psi, alive_mask, take, candidate_mask=candidate_mask)

        before_y = previous_y
        lcc_start = time.perf_counter() if profile is not None else None
        stage_removed = 0
        while stage_removed < len(chosen):
            batch_size = min(record_step, len(chosen) - stage_removed)
            batch = chosen[stage_removed : stage_removed + batch_size]
            G_work = remove_node(G_work, batch)
            alive_mask[np.asarray(batch, dtype=int)] = False
            removed += len(batch)
            stage_removed += len(batch)
            current_y = get_component_size(G_work) / initial_lcc if alive_mask.any() else 0.0
            x_vals.append(removed / n)
            y_vals.append(current_y)
        if profile is not None and lcc_start is not None:
            profile["lcc_update_seconds"] = profile.get("lcc_update_seconds", 0.0) + time.perf_counter() - lcc_start

        after_y = y_vals[-1]
        lcc_drop = before_y - after_y
        removed_fraction = removed / n
        actual_chunk_fraction = stage_removed / n if n > 0 else 0.0
        lcc_slope = lcc_drop / actual_chunk_fraction if actual_chunk_fraction > 0 else 0.0
        slow_chunk = lcc_drop < velocity_threshold

        next_stage = stage
        next_low_velocity_count = low_velocity_count + 1 if slow_chunk else 0
        if after_y <= late_lcc_threshold:
            next_stage = 3
            next_low_velocity_count = 0
        elif (
            stage == 1
            and chunk_idx >= stage1_min_chunks
            and (next_low_velocity_count >= patience or removed_fraction >= stage1_max_fraction)
        ):
            next_stage = 2
            next_low_velocity_count = 0
        elif stage == 2 and next_low_velocity_count >= patience:
            next_stage = 3
            next_low_velocity_count = 0
        if next_stage > max_stage:
            next_stage = max_stage

        finite_errors = sigma_errors[np.isfinite(sigma_errors)] if sigma_errors.size else np.array([])
        best_sigma_error = float(finite_errors.min()) if finite_errors.size else np.nan
        stage_log.append(
            {
                "chunk": chunk_idx,
                "stage": stage,
                "next_stage": next_stage,
                "sigma_mode": sigma_mode,
                "sigma": float(sigma_stage),
                "actual_removed": int(stage_removed),
                "removed_fraction": removed_fraction,
                "lcc_before": before_y,
                "lcc_after": after_y,
                "lcc_drop": lcc_drop,
                "lcc_slope": lcc_slope,
                "boundary_nodes": candidate_stats.get("boundary_nodes", 0),
                "candidate_nodes": candidate_stats.get("candidate_nodes", 0),
                "boundary_candidate_nodes": candidate_stats.get("boundary_candidate_nodes", 0),
                "selected_boundary_count": selected_boundary_count,
                "selected_fallback_count": selected_fallback_count,
                "num_communities": candidate_stats.get("num_communities", 0),
            }
        )
        sigma_log.append(
            {
                "chunk": chunk_idx,
                "stage": stage,
                "sigma_mode": sigma_mode,
                "sigma": float(sigma_stage),
                "best_sigma_error": best_sigma_error,
            }
        )

        if verbose:
            print(
                f"[AS-boundary] chunk={chunk_idx}, stage={stage}, mode={sigma_mode}, "
                f"sigma={float(sigma_stage):.8g}, drop={lcc_drop:.6f}, next_stage={next_stage}, "
                f"candidates={candidate_stats.get('candidate_nodes', 0)}"
            )

        previous_y = after_y
        stage = next_stage
        low_velocity_count = next_low_velocity_count

    return np.array(x_vals), np.array(y_vals), pd.DataFrame(stage_log), pd.DataFrame(sigma_log)

def detect_communities(G_work, algorithm="greedy"):
    if algorithm != "greedy":
        raise ValueError("The verified implementation uses greedy community detection")
    if G_work.number_of_nodes()==0:
        return []
    if G_work.number_of_edges()==0:
        return [{node} for node in G_work.nodes()]
    return [set(c) for c in greedy_communities(G_work)]

def detect_communities_csr(adjacency, alive_mask, algorithm="greedy"):
    if algorithm != "greedy":
        raise ValueError("The verified implementation uses greedy community detection")
    mask=np.asarray(alive_mask,dtype=bool)
    if not mask.any():
        return []
    return [set(c) for c in greedy_communities_csr(adjacency, mask)]
