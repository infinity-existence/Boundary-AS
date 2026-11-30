// Native recurrence, retaining NumPy's own absolute/sum/max reductions.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdint.h>
#include <stdlib.h>

static int array_ok(PyObject *obj, int type, int writable) {
    if (!PyArray_Check(obj)) return 0;
    PyArrayObject *a = (PyArrayObject *)obj;
    return PyArray_NDIM(a) == 1 && PyArray_TYPE(a) == type &&
           PyArray_ISCARRAY_RO(a) && (!writable || PyArray_ISWRITEABLE(a));
}

static PyObject *iterate(PyObject *self, PyObject *args) {
    PyObject *ptr_obj, *idx_obj, *data_obj, *psi_obj;
    int max_iter, check_step;
    double dt, boundary;
    if (!PyArg_ParseTuple(args, "OOOOiidd", &ptr_obj, &idx_obj, &data_obj,
                          &psi_obj, &max_iter, &check_step, &dt, &boundary)) return NULL;
    if (!array_ok(ptr_obj, NPY_INT64, 0) || !array_ok(idx_obj, NPY_INT64, 0) ||
        !array_ok(data_obj, NPY_DOUBLE, 0) || !array_ok(psi_obj, NPY_DOUBLE, 1)) {
        PyErr_SetString(PyExc_TypeError, "Contiguous int64 CSR and float64 data/Psi required");
        return NULL;
    }
    const npy_intp n = PyArray_SIZE((PyArrayObject *)psi_obj);
    if (n <= 0 || max_iter <= 0 || check_step <= 0 || max_iter % check_step) {
        PyErr_SetString(PyExc_ValueError, "Positive sizes and whole check blocks required");
        return NULL;
    }
    if (PyArray_SIZE((PyArrayObject *)ptr_obj) != n + 1 ||
        PyArray_SIZE((PyArrayObject *)idx_obj) != PyArray_SIZE((PyArrayObject *)data_obj)) {
        PyErr_SetString(PyExc_ValueError, "Invalid CSR dimensions"); return NULL;
    }
    const int64_t *ptr = (const int64_t *)PyArray_DATA((PyArrayObject *)ptr_obj);
    const int64_t *idx = (const int64_t *)PyArray_DATA((PyArrayObject *)idx_obj);
    const double *data = (const double *)PyArray_DATA((PyArrayObject *)data_obj);
    double *psi = (double *)PyArray_DATA((PyArrayObject *)psi_obj);
    PyArrayObject *temp_array = (PyArrayObject *)PyArray_SimpleNew(1, &n, NPY_DOUBLE);
    double *inverse = (double *)malloc((size_t)n * sizeof(double));
    double *max_values = (double *)calloc((size_t)(max_iter / check_step), sizeof(double));
    if (!temp_array || !inverse || !max_values) {
        Py_XDECREF(temp_array); free(inverse); free(max_values);
        if (!PyErr_Occurred()) PyErr_NoMemory();
        return NULL;
    }
    double *temp = (double *)PyArray_DATA(temp_array);
    int flag = 1, iterations = 0, checks = 0, reason = 0;
    for (int i = 0; i < max_iter; ++i) {
        for (npy_intp k = 0; k < n; ++k) inverse[k] = 1.0 - psi[k];
        for (npy_intp row = 0; row < n; ++row) {
            double sum = 0.0;
            for (int64_t p = ptr[row]; p < ptr[row+1]; ++p) {
                // No reassociation, FMA, sorted indices or changed reduction.
                sum = sum + data[p] * inverse[idx[p]];
            }
            // scipy CSR matvec adds each row sum to a zero-initialized output.
            const double product = 0.0 + sum;
            const double difference = product - psi[row];
            temp[row] = difference * dt;
        }
        for (npy_intp k = 0; k < n; ++k) psi[k] = psi[k] + temp[k];
        iterations = i + 1;
        if (i % check_step == 0) {
            // Keep NumPy's real reduction implementation (including pairwise
            // summation), rather than substituting a C for-loop over abs().
            PyObject *absolute = PyNumber_Absolute((PyObject *)temp_array);
            if (!absolute) goto error;
            PyObject *total_obj = PyArray_Sum((PyArrayObject *)absolute, 0, NPY_DOUBLE, NULL);
            Py_DECREF(absolute);
            if (!total_obj) goto error;
            const double total = PyFloat_AsDouble(total_obj);
            Py_DECREF(total_obj);
            if (PyErr_Occurred()) goto error;
            if (total < boundary) { reason = 1; ++checks; break; }
            PyObject *max_obj = PyArray_Max(temp_array, 0, NULL);
            if (!max_obj) goto error;
            max_values[checks] = PyFloat_AsDouble(max_obj);
            Py_DECREF(max_obj);
            if (PyErr_Occurred()) goto error;
            if (checks > 1 && max_values[checks] > max_values[checks-1] &&
                max_values[checks-1] > max_values[checks-2]) {
                flag = 0; reason = 2; ++checks; break;
            }
            ++checks;
            if (PyErr_CheckSignals() < 0) goto error;
        }
    }
    Py_DECREF(temp_array); free(inverse); free(max_values);
    return Py_BuildValue("(iiii)", flag, iterations, checks, reason);
error:
    Py_DECREF(temp_array); free(inverse); free(max_values);
    return NULL;
}

static PyMethodDef methods[] = {
    {"iterate", iterate, METH_VARARGS, "Original DomiRank recurrence with NumPy stopping reductions."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_domirank_loop", NULL, -1, methods};
PyMODINIT_FUNC PyInit__domirank_loop(void) {
    import_array();
    return PyModule_Create(&module);
}
