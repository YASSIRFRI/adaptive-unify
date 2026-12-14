# Build:  python setup.py build_ext --inplace   (run from this folder)
import os
import numpy as np, pybind11
from setuptools import Extension, setup
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # for hannlib/core/base.h (distance kernels)
setup(name="mvcc_hnsw", version="0.1",
      ext_modules=[Extension("mvcc_hnsw", ["bindings.cpp"], include_dirs=[pybind11.get_include(), np.get_include(), ".", root],
                             language="c++", extra_compile_args=["-O3", "-march=native", "-std=c++14", "-fopenmp", "-fvisibility=hidden"],
                             extra_link_args=["-fopenmp", "-pthread"])])
