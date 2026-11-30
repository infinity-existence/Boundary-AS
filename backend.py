"""SIMD4 global candidates, native scalar/LCC/CNM and one persistent pool."""
from pathlib import Path
import importlib.util
import ctypes
import hashlib
import multiprocessing as mp
import os
import time
import numpy as np
import scipy.sparse as sparse
import scipy.sparse as sp
import networkx as nx
HERE=Path(__file__).resolve().parent
NATIVE=HERE/"native"
AUDIT={"global": [], "local": [], "partitions": []}
POOL=None
POOL_CREATES=0
ACTUAL_POOL_COUNTS=[]
SHARED_CSR=None
WORKER_CSR=None
WORKER_CSR_CACHE=None
CSR_STATS={}
_native_runtime_dir=os.environ.get("DOMIRANK_NATIVE_RUNTIME_DIR")
if os.name == "nt" and _native_runtime_dir:
    _native_dll_cookie=os.add_dll_directory(_native_runtime_dir)

def _init_worker_csr(indptr,indices,data,n,capacity,index_dtype):
    global WORKER_CSR,WORKER_CSR_CACHE
    WORKER_CSR=(indptr,indices,data,int(n),int(capacity),np.dtype(index_dtype))
    WORKER_CSR_CACHE=None

def _publish_csr(graph):
    start=time.perf_counter()
    if SHARED_CSR is None:
        raise RuntimeError("shared CSR buffers are not initialized")
    n=int(graph.shape[0]); nnz=int(graph.nnz)
    if n!=SHARED_CSR["n"] or nnz>SHARED_CSR["capacity"]:
        raise ValueError("CSR snapshot exceeds shared buffer capacity")
    index_dtype=SHARED_CSR['index_dtype']
    ptr=np.frombuffer(SHARED_CSR["indptr"],dtype=index_dtype,count=n+1)
    idx=np.frombuffer(SHARED_CSR["indices"],dtype=index_dtype,count=SHARED_CSR["capacity"])
    dat=np.frombuffer(SHARED_CSR["data"],dtype=np.float64,count=SHARED_CSR["capacity"])
    ptr[:] = np.asarray(graph.indptr,dtype=index_dtype)
    idx[:nnz] = np.asarray(graph.indices,dtype=index_dtype)
    dat[:nnz] = np.asarray(graph.data,dtype=np.float64)
    epoch=int(SHARED_CSR.get('epoch',0))+1
    SHARED_CSR['epoch']=epoch
    CSR_STATS['publish_calls']+=1
    CSR_STATS['published_bytes']+=index_dtype.itemsize*(n+1+nnz)+8*nnz
    CSR_STATS['publish_seconds']+=time.perf_counter()-start
    return n,nnz,epoch

def _worker_graph(n,nnz,epoch):
    global WORKER_CSR_CACHE
    if WORKER_CSR_CACHE is not None and WORKER_CSR_CACHE['epoch']==int(epoch):
        return WORKER_CSR_CACHE['graph'],(WORKER_CSR_CACHE['indptr64'],WORKER_CSR_CACHE['indices64']),False,0.0
    if WORKER_CSR is None:
        raise RuntimeError("fork worker CSR buffers were not initialized")
    ptr0,idx0,data0,capacity_n,capacity,index_dtype=WORKER_CSR
    if int(n)!=capacity_n or int(nnz)>capacity:
        raise ValueError("invalid shared CSR metadata")
    ptr=np.frombuffer(ptr0,dtype=index_dtype,count=int(n)+1)
    idx=np.frombuffer(idx0,dtype=index_dtype,count=int(nnz))
    dat=np.frombuffer(data0,dtype=np.float64,count=int(nnz))
    ptr.setflags(write=False); idx.setflags(write=False); dat.setflags(write=False)
    graph=sp.csr_array((dat,idx,ptr),shape=(int(n),int(n)),copy=False)
    if (int(ptr[-1])!=int(nnz) or any(a.flags.writeable for a in (graph.indptr,graph.indices,graph.data))
        or not np.shares_memory(graph.indptr,ptr)
        or (nnz and (not np.shares_memory(graph.indices,idx) or not np.shares_memory(graph.data,dat)))):
        raise RuntimeError('Worker CSR must be a read-only zero-copy view of the published snapshot')
    cache_start=time.perf_counter()
    indptr64=np.ascontiguousarray(graph.indptr,dtype=np.int64)
    indices64=np.ascontiguousarray(graph.indices,dtype=np.int64)
    cache_seconds=time.perf_counter()-cache_start
    WORKER_CSR_CACHE={'epoch':int(epoch),'graph':graph,'indptr64':indptr64,'indices64':indices64}
    return graph,(indptr64,indices64),True,cache_seconds

def load_extension(name):
    import sysconfig
    path=NATIVE/(name+sysconfig.get_config_var("EXT_SUFFIX"))
    if not path.is_file():
        raise RuntimeError(f"Missing compatible native library: {path}; see README.md")
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_extension=load_extension("_domirank_loop")
_batch_extension=load_extension("_domirank_batch")

def _unsupported(*args,**kwargs):
    raise ValueError("Finite float64 square CSR numerical solve with explicit sigma required")

def scalar_domirank(G,analytical,sigma=-1,dt=.1,epsilon=1e-5,maxIter=1000,checkStep=10,diagnostics=None):
    if analytical or maxIter<=0 or checkStep<=0 or maxIter%checkStep:
        return _unsupported(G,analytical=analytical,sigma=sigma,dt=dt,
            epsilon=epsilon,maxIter=maxIter,checkStep=checkStep)
    if isinstance(G,nx.classes.graph.Graph): G=nx.to_scipy_sparse_array(G)
    else: G=G.copy()
    if sigma==-1:
        sigma,_=optimal_sigma_safe(G,analytical=False,dt=dt,epsilon=epsilon,maxIter=maxIter,checkStep=checkStep)
    scaled=sigma*G.astype(np.float64)
    if (not isinstance(scaled,(sp.csr_array,sp.csr_matrix)) or scaled.shape[0]<1
        or scaled.shape[0]!=scaled.shape[1] or scaled.dtype!=np.dtype(np.float64)):
        return _unsupported(G,analytical=False,sigma=sigma,dt=dt,
            epsilon=epsilon,maxIter=maxIter,checkStep=checkStep)
    n=scaled.shape[0]
    psi=np.ones(n,dtype=np.float64)/n
    dt=np.float64(dt)
    boundary=epsilon*n*dt
    if np.asarray(boundary).dtype!=np.dtype(np.float64) or not np.isfinite(dt) or not np.isfinite(scaled.data).all():
        return _unsupported(G,analytical=False,sigma=sigma,dt=dt,
            epsilon=epsilon,maxIter=maxIter,checkStep=checkStep)
    ptr=np.ascontiguousarray(scaled.indptr,dtype=np.int64)
    indices=np.ascontiguousarray(scaled.indices,dtype=np.int64)
    values=np.ascontiguousarray(scaled.data,dtype=np.float64)
    flag,iterations,checks,reason=_extension.iterate(ptr,indices,values,psi,int(maxIter),int(checkStep),float(dt),float(boundary))
    if diagnostics is not None:
        diagnostics.update(iterations=iterations,checks=checks,reason=reason,native_used=True)
    return bool(flag),psi
def solve_batch(graph, sigmas, width=4, dt=.1, epsilon=1e-5, maxIter=1000, checkStep=10,csr_structure=None):
    sigmas = list(sigmas)
    count = len(sigmas)
    if count==0: return []
    if width not in (2,4) or count>width:
        raise ValueError("Batch must fit two or four lanes")
    if (not isinstance(graph,(sp.csr_array,sp.csr_matrix)) or graph.shape[0]<1 or
        graph.shape[0]!=graph.shape[1] or maxIter<=0 or checkStep<=0 or maxIter%checkStep or
        not np.isfinite(graph.data).all() or not np.isfinite(sigmas).all() or
        not np.isfinite(dt) or any(s==-1 for s in sigmas)):
        results = []
        for sigma in sigmas:
            diagnostic = {}
            result = scalar_domirank(graph,False,sigma=sigma,dt=dt,epsilon=epsilon,
                                    maxIter=maxIter,checkStep=checkStep,diagnostics=diagnostic)
            results.append((*result,diagnostic))
        return results
    n = graph.shape[0]
    if csr_structure is None:
        ptr = np.ascontiguousarray(graph.indptr,dtype=np.int64)
        idx = np.ascontiguousarray(graph.indices,dtype=np.int64)
    else:
        ptr,idx=csr_structure
        if (ptr.dtype!=np.dtype(np.int64) or idx.dtype!=np.dtype(np.int64) or
            not ptr.flags.c_contiguous or not idx.flags.c_contiguous or
            ptr.size!=graph.shape[0]+1 or idx.size!=graph.nnz or
            ptr[-1]!=graph.nnz):
            raise ValueError('Invalid cached int64 CSR structure')
    values = np.zeros((graph.nnz,width),dtype=np.float64)
    for lane, sigma in enumerate(sigmas):
        # Direct ufunc output is bitwise-equivalent to SciPy scalar multiplication
        # for float64 CSR data, without materializing a copied sparse matrix.
        np.multiply(graph.data,float(sigma),out=values[:,lane])
    psi = np.ones((n,width),dtype=np.float64)/n
    boundary = epsilon*n*np.float64(dt)
    if not np.isfinite(values).all() or np.asarray(boundary).dtype!=np.dtype(np.float64):
        results = []
        for sigma in sigmas:
            diagnostic = {}
            result = scalar_domirank(graph,False,sigma=sigma,dt=dt,epsilon=epsilon,
                                    maxIter=maxIter,checkStep=checkStep,diagnostics=diagnostic)
            results.append((*result,diagnostic))
        return results
    info = getattr(_batch_extension,"iterate"+str(width))(ptr,idx,values,psi,count,int(maxIter),int(checkStep),float(dt),float(boundary))
    return [(bool(flag),psi[:,lane].copy(),dict(native_used=True,iterations=it,checks=checks,reason=reason))
        for lane,(flag,it,checks,reason) in enumerate(info)]

_lcc_path = NATIVE / ("reverse_lcc.dll" if os.name == "nt" else "reverse_lcc.so")
_lcc_library = ctypes.CDLL(str(_lcc_path))
_lcc_function = _lcc_library.reverse_lcc_counts
_lcc_array = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
_lcc_function.argtypes = [ctypes.c_int64, _lcc_array, _lcc_array, _lcc_array, ctypes.c_int64, _lcc_array]
_lcc_function.restype = ctypes.c_int


def reverse_lcc_curve(adjacency, attack_order, sampling=0, denominator=None):
    graph = sp.csr_array(adjacency, dtype=np.float64)
    n = graph.shape[0]
    if graph.shape != (n, n) or n < 1:
        raise ValueError("A nonempty square adjacency matrix is required")
    if (graph != graph.T).nnz:
        raise ValueError("Undirected graphs only")
    graph = graph.copy()
    graph.eliminate_zeros()
    order = np.asarray(attack_order, dtype=np.int64)
    if len(set(order.tolist())) != order.size or np.any(order < 0) or np.any(order >= n):
        raise ValueError("Deletion order must contain unique valid vertex IDs")
    order = np.ascontiguousarray(order)
    ptr = np.ascontiguousarray(graph.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(graph.indices, dtype=np.int64)
    lcc = np.empty(order.size+1, dtype=np.int64)
    status = _lcc_function(n, ptr, indices, order, order.size, lcc)
    if status:
        raise RuntimeError(f"Native union-find failed with status {status}")
    step = max(1, int(np.ceil(n*0.01))) if sampling == 0 else max(1, int(sampling))
    checkpoints = [0]
    removed = 0
    while removed < len(order):
        removed = min(removed+step, len(order))
        checkpoints.append(removed)
    denom = n if denominator is None else int(denominator)
    x = np.asarray([r/denom for r in checkpoints], dtype=float)
    y = np.asarray([int(lcc[r])/int(lcc[0]) for r in checkpoints], dtype=float)
    return x, y

def network_attack_sampled(adjacency, order, sampling=0):
    return reverse_lcc_curve(adjacency, list(order)[:adjacency.shape[0]-1], sampling)

_greedy_path=NATIVE/("greedy_cnm.dll" if os.name=="nt" else "greedy_cnm.so")
_greedy_library=ctypes.CDLL(str(_greedy_path))
_greedy_function=_greedy_library.greedy_cnm
_i64=np.ctypeslib.ndpointer(dtype=np.int64,ndim=1,flags="C_CONTIGUOUS")
_f64=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")
_greedy_function.argtypes=[ctypes.c_int64,ctypes.c_int64,_i64,_i64,_i64,_i64,_i64,_f64,
                     ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64)]
_greedy_function.restype=ctypes.c_int
_greedy_csr_function=_greedy_library.greedy_cnm_csr
_u8=np.ctypeslib.ndpointer(dtype=np.uint8,ndim=1,flags="C_CONTIGUOUS")
_greedy_csr_function.argtypes=[ctypes.c_int64,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int32,
    _u8,_i64,_i64,_i64,_i64,_f64,ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64)]
_greedy_csr_function.restype=ctypes.c_int


def greedy_modularity_native(graph,trace=None,stats=None):
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Simple undirected graph required")
    nodes=list(graph)
    if not nodes:
        return []
    if any(not isinstance(u,(int,np.integer)) for u in nodes):
        raise ValueError("Integer node labels required for exact lexicographic ties")
    if graph.number_of_edges()==0:
        return [frozenset([u]) for u in nodes]
    sorted_nodes=sorted(nodes)
    index={u:i for i,u in enumerate(sorted_nodes)}
    edges=list(graph.edges())
    if any(u==v for u,v in edges):
        raise ValueError("Self loops are outside the experimental kernel's scope")
    left=np.ascontiguousarray([index[u] for u,v in edges],dtype=np.int64)
    right=np.ascontiguousarray([index[v] for u,v in edges],dtype=np.int64)
    n=len(nodes)
    roots=np.empty(n,dtype=np.int64)
    us=np.empty(max(1,n-1),dtype=np.int64)
    vs=np.empty(max(1,n-1),dtype=np.int64)
    gains=np.empty(max(1,n-1),dtype=np.float64)
    merge_count,max_heap=ctypes.c_int64(),ctypes.c_int64()
    code=_greedy_function(n,len(edges),left,right,roots,us,vs,gains,ctypes.byref(merge_count),ctypes.byref(max_heap))
    if code:
        raise RuntimeError(f"Native Greedy failed with status {code}")
    if trace is not None:
        trace.extend((int(sorted_nodes[int(us[i])]),int(sorted_nodes[int(vs[i])]),float(gains[i])) for i in range(merge_count.value))
    # NetworkX keeps dict insertion order for the surviving community IDs.
    # Build by survivor ID, then select surviving IDs in original node order;
    # iteration by the first member of each group would not preserve this.
    groups={}
    for u in nodes:
        survivor=sorted_nodes[int(roots[index[u]])]
        groups.setdefault(survivor,set()).add(u)
    ordered=[frozenset(groups[u]) for u in nodes if u in groups]
    if stats is not None:
        stats.update(merges=merge_count.value,max_heap_items=max_heap.value,nodes=n,edges=len(edges))
    return sorted(ordered,key=len,reverse=True)

def greedy_modularity_csr(adjacency, alive_mask, trace=None, stats=None):
    """Run the retained CNM kernel directly on an alive-induced CSR graph."""
    graph=sp.csr_array(adjacency,copy=False)
    n=int(graph.shape[0])
    if graph.shape!=(n,n):
        raise ValueError("Square CSR adjacency required")
    mask=np.ascontiguousarray(np.asarray(alive_mask,dtype=np.uint8))
    if mask.size!=n:
        raise ValueError("alive_mask size mismatch")
    ptr=np.asarray(graph.indptr)
    idx=np.asarray(graph.indices)
    if ptr.dtype!=idx.dtype or ptr.dtype not in (np.dtype(np.int32),np.dtype(np.int64)):
        ptr=np.ascontiguousarray(ptr,dtype=np.int64)
        idx=np.ascontiguousarray(idx,dtype=np.int64)
    else:
        ptr=np.ascontiguousarray(ptr)
        idx=np.ascontiguousarray(idx)
    active_nodes=np.empty(n,dtype=np.int64)
    roots=np.empty(n,dtype=np.int64)
    trace_u=np.empty(max(1,n-1),dtype=np.int64)
    trace_v=np.empty(max(1,n-1),dtype=np.int64)
    trace_gain=np.empty(max(1,n-1),dtype=np.float64)
    merge_count=ctypes.c_int64()
    max_heap=ctypes.c_int64()
    edge_count=ctypes.c_int64()
    code=_greedy_csr_function(n,ptr.ctypes.data_as(ctypes.c_void_p),
        idx.ctypes.data_as(ctypes.c_void_p),int(ptr.dtype.itemsize),mask,active_nodes,roots,
        trace_u,trace_v,trace_gain,ctypes.byref(merge_count),ctypes.byref(max_heap),
        ctypes.byref(edge_count))
    if code:
        raise RuntimeError(f"Native CSR CNM failed with status {code}")
    active_n=int(mask.sum())
    active=active_nodes[:active_n]
    if trace is not None:
        trace.extend((int(active[int(trace_u[i])]),int(active[int(trace_v[i])]),
                      float(trace_gain[i])) for i in range(merge_count.value))
    groups={}
    for i,node in enumerate(active):
        survivor=int(active[int(roots[i])])
        groups.setdefault(survivor,set()).add(int(node))
    ordered=[frozenset(groups[int(node)]) for node in active if int(node) in groups]
    result=sorted(ordered,key=len,reverse=True)
    if stats is not None:
        stats.update(merges=merge_count.value,max_heap_items=max_heap.value,
                     nodes=active_n,edges=edge_count.value)
    return result


def fingerprint(flag,scores):
    return dict(converged=bool(flag),scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest())


def domirank(*args,**kwargs):
    diagnostic={}
    flag,scores=scalar_domirank(*args,**kwargs,diagnostics=diagnostic)
    AUDIT["local"].append(dict(**fingerprint(flag,scores),diagnostic=diagnostic))
    return flag,scores


def alive_attack_auc(adjacency,alive_mask,scores,sampling):
    from algorithm import adaptive_choose_alive_nodes,curve_auc
    count=int(alive_mask.sum())
    if count<=1:
        return 0.0
    order=adaptive_choose_alive_nodes(scores,alive_mask,count-1)
    x,y=reverse_lcc_curve(adjacency,order,max(1,int(sampling)),denominator=count)
    return curve_auc(x,y)


def greedy_communities(graph):
    trace=[]
    groups=greedy_modularity_native(graph,trace=trace)
    AUDIT["partitions"].append([sorted(int(n) for n in c) for c in groups])
    return groups

def greedy_communities_csr(graph,alive_mask):
    stats={}
    groups=greedy_modularity_csr(graph,alive_mask,stats=stats)
    if stats.get("edges",0)>0:
        AUDIT["partitions"].append([sorted(int(n) for n in c) for c in groups])
    return groups


def evaluate_group(payload):
    n,nnz,epoch,candidates,opts,sampling=payload
    graph,csr_structure,cache_built,cache_seconds=_worker_graph(n,nnz,epoch)
    from algorithm import generate_attack,curve_auc
    results=solve_batch(graph,[sigma for i,sigma in candidates],width=4,csr_structure=csr_structure,**opts)
    rows=[]
    for (i,sigma),(flag,scores,diagnostic) in zip(candidates,results):
        # Preserve original global-candidate behavior even for flag=False.
        order=generate_attack(scores)
        x,y=network_attack_sampled(graph,order,sampling)
        audit=fingerprint(flag,scores)
        audit["order_sha256"]=hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest()
        rows.append((i,curve_auc(x,y),audit,diagnostic))
    return rows,cache_built,cache_seconds

def evaluate_shared_group(payload):
    rows,cache_built,cache_seconds=evaluate_group(payload)
    # Reaching this return also verifies the read-only zero-copy view contract.
    return rows,os.getpid(),cache_built,cache_seconds


def optimal_sigma_safe(spArray,analytical,endVal=0,startval=.000001,iterationNo=100,dt=.1,
                       epsilon=1e-5,maxIter=100,checkStep=10,maxDepth=100,sampling=0):
    from algorithm import find_eigenvalue
    if analytical:
        raise ValueError("Only numerical DomiRank is supported")
    if POOL is None:
        raise RuntimeError("Use run.py to activate the persistent pool")
    if endVal==0:
        endVal=find_eigenvalue(spArray)
    endval=-.999999/endVal
    tempRange=np.arange(startval,endval+(endval-startval)/iterationNo,(endval-startval)/iterationNo)
    candidates=[(i,float(sigma)) for i,sigma in enumerate(tempRange)]
    opts=dict(dt=dt,epsilon=epsilon,maxIter=maxIter,checkStep=checkStep)
    n,nnz,epoch=_publish_csr(spArray)
    groups=[(n,nnz,epoch,candidates[i:i+4],opts,sampling) for i in range(0,len(candidates),4)]
    map_start=time.perf_counter()
    mapped=POOL.map(evaluate_shared_group,groups,chunksize=1)
    CSR_STATS['map_seconds']+=time.perf_counter()-map_start
    CSR_STATS['candidate_groups']+=len(groups)
    CSR_STATS['worker_view_checks']+=len(mapped)
    CSR_STATS['worker_pids']=sorted(set(CSR_STATS['worker_pids']) | {pid for _,pid,_,_ in mapped})
    CSR_STATS['worker_structure_cache_builds']+=sum(bool(built) for _,_,built,_ in mapped)
    CSR_STATS['worker_structure_cache_seconds']+=sum(seconds for _,_,_,seconds in mapped)
    rows=[row for group,_,_,_ in mapped for row in group]
    for row in rows:
        if len(row)>4:
            for key,value in row[4].items():
                UNIT_KERNEL_STATS[key]+=value
    assert [r[0] for r in rows]==list(range(len(tempRange)))
    errors=np.array([r[1] for r in rows])
    selected=tempRange[np.where(errors==errors.min())[0][-1]]
    AUDIT["global"].append([dict(candidate=int(r[0]),**r[2],diagnostic=r[3]) for r in rows])
    return selected,errors


class Runtime:
    def __init__(self,workers=4,graph=None):
        self.workers=workers
        self.graph=graph

    def __enter__(self):
        global POOL,POOL_CREATES,SHARED_CSR,WORKER_CSR_CACHE
        if POOL is not None:
            raise RuntimeError("Runtime already active")
        if os.name != "posix":
            raise RuntimeError("single_initial_sigma_search_fork requires a Linux/POSIX host")
        setup_start=time.perf_counter()
        CSR_STATS.clear()
        CSR_STATS.update(publish_calls=0,published_bytes=0,publish_seconds=0.0,map_seconds=0.0,
                         candidate_groups=0,worker_view_checks=0,worker_pids=[],
                         worker_structure_cache_builds=0,worker_structure_cache_seconds=0.0)
        if self.graph is None or not isinstance(self.graph,(sp.csr_array,sp.csr_matrix)):
            raise ValueError("Runtime requires the original CSR graph")
        n=int(self.graph.shape[0]); capacity=max(1,int(self.graph.nnz))
        index_dtype=np.dtype(self.graph.indices.dtype)
        if index_dtype not in (np.dtype(np.int32),np.dtype(np.int64)) or self.graph.indptr.dtype!=index_dtype:
            raise TypeError(f"Unsupported CSR index dtype: {self.graph.indptr.dtype}, {self.graph.indices.dtype}")
        ctx=mp.get_context("fork")
        typecode="i" if index_dtype==np.dtype(np.int32) else "q"
        indptr=ctx.RawArray(typecode,n+1)
        indices=ctx.RawArray(typecode,capacity)
        data=ctx.RawArray("d",capacity)
        SHARED_CSR={"indptr":indptr,"indices":indices,"data":data,"n":n,"capacity":capacity,
                    "index_dtype":index_dtype,"epoch":0}
        CSR_STATS['allocated_bytes']=index_dtype.itemsize*(n+1+capacity)+8*capacity
        POOL=ctx.Pool(processes=self.workers,initializer=_init_worker_csr,
                      initargs=(indptr,indices,data,n,capacity,index_dtype))
        POOL_CREATES+=1
        ACTUAL_POOL_COUNTS.append(POOL._processes)
        CSR_STATS['allocation_and_pool_setup_seconds']=time.perf_counter()-setup_start
        return self

    def __exit__(self,kind,value,tb):
        global POOL,SHARED_CSR,WORKER_CSR,WORKER_CSR_CACHE
        if POOL is not None:
            if kind is None:
                POOL.close()
            else:
                POOL.terminate()
            POOL.join()
            POOL=None
        SHARED_CSR=None
        WORKER_CSR=None
        WORKER_CSR_CACHE=None

# Candidate additions are confined to this standalone package.
from backend_optimizations import install as _install_optimizations
import sys as _sys
_install_optimizations(_sys.modules[__name__])
