"""Single entry point: arbitrary edge-list network or all bundled datasets."""
from pathlib import Path
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse,csv,hashlib,json,sys,time
HERE=Path(__file__).resolve().parent

def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")

def load_graph(path):
    import networkx as nx
    path=Path(path).resolve()
    graph=nx.Graph()
    if path.suffix.lower()==".csv":
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            fields={k.strip().lower():k for k in reader.fieldnames or []}
            if not {"source","target"}<=set(fields):
                raise ValueError("CSV needs source,target column headers")
            for row in reader:
                graph.add_edge(row[fields["source"]],row[fields["target"]])
    elif path.suffix.lower()==".mtx":
        with path.open(encoding="utf-8-sig") as f:
            rows=(line.strip() for line in f)
            rows=[line for line in rows if line and not line.startswith("%")]
        if not rows:raise ValueError("Empty Matrix Market network")
        n,m,edges=map(int,rows[0].split())
        if n!=m or len(rows)-1!=edges:raise ValueError("Invalid square Matrix Market dimensions/count")
        graph.add_nodes_from(range(1,n+1))
        for row in rows[1:]:
            fields=row.replace(","," ").split()
            u,v=map(int,fields[:2])
            if not (1<=u<=n and 1<=v<=n):raise ValueError("Matrix Market index out of bounds")
            graph.add_edge(u,v)
    else:
        # NetworkX reader retains the bundled network insertion order and labels.
        # Two columns, whitespace separated; '#' and '%' comments are supported.
        with path.open(encoding="utf-8-sig") as f:
            rows=(line for line in f if not line.lstrip().startswith(("#","%")))
            graph=nx.parse_edgelist(rows,comments="#",create_using=nx.Graph(),data=True)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    if any(float(data.get("weight",1))!=1 for u,v,data in graph.edges(data=True)):
        raise ValueError("This verified implementation expects an unweighted network; weighted edges are not silently discarded")
    labels=list(graph.nodes())
    graph=nx.convert_node_labels_to_integers(graph)
    if len(graph)<3:raise ValueError("Use a network with at least three nodes for the verified spectral search")
    return graph,labels

def run_network(path,outdir,plot=False,workers=4,variant="combined"):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("This release requires Linux fork; on Windows, run it in a Linux environment such as WSL2.")
    import numpy as np
    import pandas as pd
    import networkx as nx
    import scipy
    from experiment_support import configure, SEARCH_AUDIT
    backend,algo=configure(variant)
    start=time.perf_counter()
    graph,labels=load_graph(path)
    outdir=Path(outdir)
    outdir.mkdir(parents=True,exist_ok=False)
    np.random.seed(42)
    adjacency=nx.to_scipy_sparse_array(graph,dtype=np.float64,format="csr")
    n=len(graph)
    selections=[]
    removed=[]
    choose=algo.choose_alive_nodes_from_scores
    remove=algo.remove_node
    def observed_remove(graph,nodes):
        ids=[int(nodes)] if isinstance(nodes,(int,np.integer)) else [int(node) for node in nodes]
        removed.extend(ids)
        return remove(graph,nodes)
    def observed_choose(*args,**kwargs):
        nodes=choose(*args,**kwargs)
        selections.append(nodes)
        return nodes
    algo.choose_alive_nodes_from_scores=observed_choose
    algo.remove_node=observed_remove
    # Empty graph has no meaningful spectral search; preserve isolated vertices.
    trivial=adjacency.nnz==0
    try:
        runtime=backend.Runtime(workers,adjacency)
        with runtime:
            t=time.perf_counter()
            eigenvalue=0.0 if trivial else algo.find_eigenvalue(adjacency)
            eigen_seconds=time.perf_counter()-t
            t=time.perf_counter()
            # The original preparation search was overwritten by chunk 1 before
            # any removal. Keep the original eigenvalue call schedule and the
            # decision-making chunk-1 search, eliminating only that unused work.
            # Zero is a placeholder: nonempty graphs overwrite it in chunk 1;
            # edge-free graphs never need a spectral search.
            sigma=0.0
            initial_errors=np.array([],dtype=np.float64)
            initial_seconds=0.0
            first_global_result={}
            profile={}
            t=time.perf_counter()
            x,y,stages,sigmas=algo.dynamic_domirank_adaptive_stage_boundary_curve(
                adjacency,graph,analytical=False,recompute_fraction=.05,record_fraction=.01,
                initial_sigma=sigma,initial_lambda=eigenvalue,sigma_iterationNo=100,
                local_iterationNo=15,local_window=.3,velocity_threshold=.02,patience=2,
                late_lcc_threshold=.15,stage1_min_chunks=1,stage1_max_fraction=.2,
                community_algorithm="greedy",boundary_stage=2,max_stage=3,
                boundary_strategy="boundary_only",boundary_candidate_fraction=.2,
                domirank_candidate_fraction=.3,boundary_quota=.5,min_candidate_multiplier=2.,
                dt=.1,epsilon=1e-5,maxIter=1000,checkStep=10,profile=profile,
                first_global_result=first_global_result)
            loop_seconds=time.perf_counter()-t
            if first_global_result:
                sigma=first_global_result["sigma"]
                initial_errors=first_global_result["errors"]
    finally:
        algo.choose_alive_nodes_from_scores=choose
        algo.remove_node=remove
    pd.DataFrame(dict(removed_fraction=x,normalized_lcc=y)).to_csv(outdir/"curve.csv",index=False)
    stages.to_csv(outdir/"stages.csv",index=False)
    sigmas.to_csv(outdir/"sigma.csv",index=False)
    np.save(outdir/"initial_sigma_errors.npy",initial_errors)
    write_json(outdir/"selections.json",selections)
    write_json(outdir/"partitions.json",backend.AUDIT["partitions"])
    write_json(outdir/"solver_audit.json",backend.AUDIT)
    write_json(outdir/"search_errors.json",SEARCH_AUDIT)
    write_json(outdir/"node_labels.json",[str(label) for label in labels])
    # Record actual removals, including the deterministic edge-free tail.
    assert len(removed)==n-1 and len(set(removed))==len(removed)
    pd.DataFrame(dict(step=range(1,len(removed)+1),node_id=removed,
        original_label=[str(labels[node]) for node in removed])).to_csv(outdir/"attack_order.csv",index=False)
    result=dict(status="complete",input_file=str(Path(path).resolve()),
        input_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),graph_nodes=n,
        graph_edges=graph.number_of_edges(),auc=algo.curve_auc(x,y),initial_sigma=float(sigma),
        eigenvalue=float(eigenvalue),eigenvalue_seconds=eigen_seconds,initial_sigma_seconds=initial_seconds,
        curve_loop_seconds=loop_seconds,algorithm_seconds=eigen_seconds+initial_seconds+loop_seconds,
        run_with_cleanup_seconds=time.perf_counter()-start,workers=workers,actual_pool_counts=backend.ACTUAL_POOL_COUNTS,
        pool_creates=backend.POOL_CREATES,pool_closed=backend.POOL is None,profile=profile,
        shared_csr_stats=getattr(backend,"CSR_STATS",{}),
        search_optimization=dict(name="drop_unused_preparation_search",
            original_graph_global_searches=0 if trivial else 1,
            global_search_calls=len(backend.AUDIT["global"]),
            initial_sigma_source="edge_free" if trivial else "decision_making_chunk_1_search",
            initial_sigma_errors_source="edge_free" if trivial else "decision_making_chunk_1_search",
            initial_sigma_seconds_semantics="zero; first search is included in curve_loop_seconds"),
        packages=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__,pandas=pd.__version__),
        configuration=dict(global_solver="SIMD4",local_solver="single_sigma_native",community="CNM_greedy",
            community_input="original_csr_plus_alive_mask_direct_native",
            boundary_strategy="boundary_only",recompute_fraction=.05,record_fraction=.01,
            global_sigma_candidates=100,local_sigma_candidates=15,
            mp_start_method="fork",
            fork_shared_csr=os.environ.get("FORK_CSR_VARIANT","shared")=="shared",
            shared_csr_transport=("RawArray-backed inherited read-only worker view"
                if os.environ.get("FORK_CSR_VARIANT","shared")=="shared"
                else "pickle full CSR graph per task"),
            search_eval_kernel=("baseline_sparse_copy"
                if os.environ.get("SEARCH_EVAL_VARIANT","optimized")=="baseline"
                else "cached_csr_structure_and_direct_scaled_values")))
    from experiment_support import finish_result
    finish_result(result,backend,variant)
    write_json(outdir/"result.json",result)
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots()
        ax.plot(x,y)
        ax.set(xlabel="Removed node fraction",ylabel="Normalized LCC")
        fig.tight_layout();fig.savefig(outdir/"curve.png",dpi=200);plt.close(fig)
    print(f"COMPLETE {Path(path).name}: AUC={result['auc']:.12g} algorithm={result['algorithm_seconds']:.3f}s -> {outdir}",flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description="Boundary-AS accelerated, unweighted undirected networks")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input",type=Path,help="New network: .txt/.edges whitespace edge list, .csv source,target, or .mtx")
    group.add_argument("--all",action="store_true",help="Run every network in datasets/")
    group.add_argument("--list",action="store_true",help="List bundled dataset files")
    p.add_argument("--outdir",type=Path,help="New output folder; defaults to timestamp under results/")
    p.add_argument("--plot",action="store_true",help="Also save curve.png (plot cost excluded from algorithm_seconds)")
    p.add_argument("--workers",type=int,default=4,help="Persistent worker processes")
    p.add_argument("--variant",choices=("combined",),default="combined")
    args=p.parse_args()
    if args.workers<1:p.error("--workers must be positive")
    if args.list:
        for file in sorted((HERE/"datasets").iterdir()):
            if file.is_file() and file.suffix.lower()==".txt":print(file.name)
        return
    out=args.outdir.resolve() if args.outdir else HERE/"results"/time.strftime("%Y%m%d_%H%M%S")
    if args.input:
        run_network(args.input,out,args.plot,args.workers,args.variant)
    else:
        import subprocess
        import json
        out.mkdir(exist_ok=False,parents=True)
        files=sorted((HERE/"datasets").glob("*.txt"))
        if not files:raise ValueError("No .txt networks found in datasets/")
        manifest=dict(status="running",networks=len(files),completed=0,results=[])
        write_json(out/"manifest.json",manifest)
        try:
            for file in files:
                target=out/file.stem
                cmd=[sys.executable,str(Path(__file__).resolve()),"--input",str(file),"--outdir",str(target),"--workers",str(args.workers)]
                cmd.extend(["--variant",args.variant])
                if args.plot:cmd.append("--plot")
                subprocess.run(cmd,check=True)
                result=json.loads((target/"result.json").read_text(encoding="utf-8"))
                manifest["results"].append(dict(dataset=file.stem,auc=result["auc"],algorithm_seconds=result["algorithm_seconds"]))
                manifest["completed"]+=1;write_json(out/"manifest.json",manifest)
            assert manifest["completed"]==len(files)
            manifest.update(status="complete",average_algorithm_seconds=sum(r["algorithm_seconds"] for r in manifest["results"])/len(files))
            write_json(out/"manifest.json",manifest)
            import csv
            with (out/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=["dataset","auc","algorithm_seconds"])
                writer.writeheader();writer.writerows(manifest["results"])
        except BaseException as exc:
            manifest.update(status="failed",error=repr(exc))
            write_json(out/"manifest.json",manifest);raise

if __name__=="__main__":main()
