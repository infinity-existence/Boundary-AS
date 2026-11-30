// Instantiated for two and four double lanes; each lane is a separate sigma.
static PyObject *BATCH_NAME(PyObject *self, PyObject *args) {
    PyObject *pobj, *iobj, *dobj, *xobj;
    int count, max_iter, check_step;
    double dt, boundary;
    if (!PyArg_ParseTuple(args, "OOOOiiidd", &pobj, &iobj, &dobj, &xobj,
                          &count, &max_iter, &check_step, &dt, &boundary)) return NULL;
    if (!array_ok(pobj, NPY_INT64, 1, 0) || !array_ok(iobj, NPY_INT64, 1, 0) ||
        !array_ok(dobj, NPY_DOUBLE, 1, 0) || !array_ok(xobj, NPY_DOUBLE, 2, 1)) {
        PyErr_SetString(PyExc_TypeError, "Contiguous int64 CSR and float64 arrays required"); return NULL;
    }
    PyArrayObject *pa=(PyArrayObject*)pobj, *ia=(PyArrayObject*)iobj;
    PyArrayObject *da=(PyArrayObject*)dobj, *xa=(PyArrayObject*)xobj;
    npy_intp n=PyArray_DIM(xa,0), nnz=PyArray_SIZE(ia);
    if (n<=0 || count<=0 || count>LANES || max_iter<=0 || check_step<=0 || max_iter%check_step ||
        PyArray_SIZE(pa)!=n+1 || PyArray_SIZE(da)!=LANES || PyArray_DIM(xa,1)!=LANES) {
        PyErr_SetString(PyExc_ValueError, "Invalid batch dimensions or settings"); return NULL;
    }
    const int64_t *ptr=(const int64_t*)PyArray_DATA(pa), *idx=(const int64_t*)PyArray_DATA(ia);
    const double *values=(const double*)PyArray_DATA(da);
    double *psi=(double*)PyArray_DATA(xa);
    if (ptr[0]!=0 || ptr[n]!=nnz) { PyErr_SetString(PyExc_ValueError,"Invalid CSR bounds"); return NULL; }
    for (npy_intp row=0;row<n;++row) if (ptr[row]<0 || ptr[row]>ptr[row+1]) {
        PyErr_SetString(PyExc_ValueError,"Invalid CSR pointers"); return NULL;
    }
    for (npy_intp q=0;q<nnz;++q) if (idx[q]<0 || idx[q]>=n) {
        PyErr_SetString(PyExc_ValueError,"Invalid CSR indices"); return NULL;
    }
    PyArrayObject *temps[LANES]={0};
    double *temp[LANES]={0};
    double *inverse=(double*)malloc((size_t)n*LANES*sizeof(double));
    double *max_values=(double*)calloc((size_t)LANES*(max_iter/check_step),sizeof(double));
    if (!inverse || !max_values) { PyErr_NoMemory(); goto error; }
    for (int c=0;c<count;++c) {
        temps[c]=(PyArrayObject*)PyArray_SimpleNew(1,&n,NPY_DOUBLE);
        if (!temps[c]) goto error;
        temp[c]=(double*)PyArray_DATA(temps[c]);
    }
    int active[LANES]={0}, flag[LANES]={0}, iterations[LANES]={0}, checks[LANES]={0}, reason[LANES]={0};
    double masks[LANES]={0};
    int remaining=count;
    for (int c=0;c<count;++c) { active[c]=1; flag[c]=1; masks[c]=-1.0; }
    VTYPE mask=VLOAD(masks);
    const VTYPE one=VSET(1.0), zero=VSET(0.0), step=VSET(dt);
    // Every stored edge has weight exactly +1.0: retain sigma per lane.
    const VTYPE sigma_lanes=VLOAD(values);
    for (int iteration=0;iteration<max_iter && remaining;++iteration) {
        // Full prior-state snapshot before any row is updated.
        for (npy_intp row=0;row<n;++row)
            VSTORE(inverse+row*LANES,VSUB(one,VLOAD(psi+row*LANES)));
        const int checking=(iteration%check_step==0);
        for (npy_intp row=0;row<n;++row) {
            VTYPE sum=zero;
            // No horizontal SIMD reduction: each lane adds edges in CSR order.
            for (int64_t q=ptr[row];q<ptr[row+1];++q)
                sum=VADD(sum,VMUL(sigma_lanes,VLOAD(inverse+idx[q]*LANES)));
            VTYPE old=VLOAD(psi+row*LANES);
            VTYPE delta=VMUL(VSUB(VADD(zero,sum),old),step);
            VSTORE(psi+row*LANES,VBLEND(old,VADD(old,delta),mask));
            // Only checkpoints observe delta; keep each lane contiguous for NumPy.
            if (checking) {
                double lane_delta[LANES];
                VSTORE(lane_delta,delta);
                for (int c=0;c<count;++c) if (active[c]) temp[c][row]=lane_delta[c];
            }
        }
        for (int c=0;c<count;++c) if (active[c]) {
            iterations[c]=iteration+1;
            if (!checking) continue;
            PyObject *absolute=PyNumber_Absolute((PyObject*)temps[c]);
            if (!absolute) goto error;
            PyObject *total_obj=PyArray_Sum((PyArrayObject*)absolute,0,NPY_DOUBLE,NULL);
            Py_DECREF(absolute);
            if (!total_obj) goto error;
            double total=PyFloat_AsDouble(total_obj);
            Py_DECREF(total_obj);
            if (PyErr_Occurred()) goto error;
            if (total<boundary) {
                reason[c]=1; ++checks[c]; active[c]=0; masks[c]=0.0; --remaining; continue;
            }
            PyObject *maximum=PyArray_Max(temps[c],0,NULL);
            if (!maximum) goto error;
            size_t offset=(size_t)c*(max_iter/check_step);
            double *history=max_values+offset;
            history[checks[c]]=PyFloat_AsDouble(maximum);
            Py_DECREF(maximum);
            if (PyErr_Occurred()) goto error;
            if (checks[c]>1 && history[checks[c]]>history[checks[c]-1] &&
                history[checks[c]-1]>history[checks[c]-2]) {
                flag[c]=0; reason[c]=2; active[c]=0; masks[c]=0.0; --remaining;
            }
            ++checks[c];
            if (PyErr_CheckSignals()<0) goto error;
        }
        if (checking) mask=VLOAD(masks);
    }
    PyObject *result=PyList_New(count);
    if (!result) goto error;
    for (int c=0;c<count;++c) {
        PyObject *item=Py_BuildValue("(iiii)",flag[c],iterations[c],checks[c],reason[c]);
        if (!item) { Py_DECREF(result); goto error; }
        PyList_SET_ITEM(result,c,item);
    }
    for (int c=0;c<count;++c) Py_XDECREF(temps[c]);
    free(inverse); free(max_values);
    return result;
error:
    for (int c=0;c<count && c<LANES;++c) Py_XDECREF(temps[c]);
    free(inverse); free(max_values);
    return NULL;
}
