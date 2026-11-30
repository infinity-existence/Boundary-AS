#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>

static int array_ok(PyObject *obj,int type,int dims,int writable) {
    if (!PyArray_Check(obj)) return 0;
    PyArrayObject *a=(PyArrayObject*)obj;
    return PyArray_NDIM(a)==dims && PyArray_TYPE(a)==type &&
        PyArray_ISCARRAY_RO(a) && (!writable || PyArray_ISWRITEABLE(a));
}

#define LANES 4
#define BATCH_NAME iterate4
#define VTYPE __m256d
#define VLOAD _mm256_loadu_pd
#define VSTORE _mm256_storeu_pd
#define VSET _mm256_set1_pd
#define VADD _mm256_add_pd
#define VSUB _mm256_sub_pd
#define VMUL _mm256_mul_pd
#define VBLEND _mm256_blendv_pd
#include "unit_batch_body.h"
#undef LANES
#undef BATCH_NAME
#undef VTYPE
#undef VLOAD
#undef VSTORE
#undef VSET
#undef VADD
#undef VSUB
#undef VMUL
#undef VBLEND

#define LANES 2
#define BATCH_NAME iterate2
#define VTYPE __m128d
#define VLOAD _mm_loadu_pd
#define VSTORE _mm_storeu_pd
#define VSET _mm_set1_pd
#define VADD _mm_add_pd
#define VSUB _mm_sub_pd
#define VMUL _mm_mul_pd
#define VBLEND _mm_blendv_pd
#include "unit_batch_body.h"

static PyMethodDef methods[]={
    {"iterate4",iterate4,METH_VARARGS,"Four independent sigma lanes, original NumPy stopping."},
    {"iterate2",iterate2,METH_VARARGS,"Two independent sigma lanes, original NumPy stopping."},
    {NULL,NULL,0,NULL}
};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_domirank_unit_batch",NULL,-1,methods};
PyMODINIT_FUNC PyInit__domirank_unit_batch(void) { import_array(); return PyModule_Create(&module); }
