from setuptools import Extension, setup

setup(ext_modules=[Extension("_cc_cache_cpu_probe", ["probe.c"])])
