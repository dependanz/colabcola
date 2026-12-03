#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *transform(PyObject *self, PyObject *arg) {
    long value = PyLong_AsLong(arg);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (value < 0 || value > 1024) {
        PyErr_SetString(PyExc_ValueError, "expected an integer in [0, 1024]");
        return NULL;
    }
    return PyLong_FromLong(value * value + 3);
}

static PyMethodDef methods[] = {
    {"transform", transform, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_cc_cache_cpu_probe", NULL, -1, methods,
};

PyMODINIT_FUNC PyInit__cc_cache_cpu_probe(void) {
    return PyModule_Create(&module);
}
