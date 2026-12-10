"""Iterative solvers for the 2D Poisson problem -Laplace(u) = f on the unit square.

Each module has a run() for its part of the report, e.g. python -m solvers.ssor:
    discretization     model problem, Ah and fh (report Sections 1.1-1.2, 2.1-2.2)
    ssor               SSOR iteration and SSOR preconditioner (Sections 1.3-1.4, 2.3-2.5)
    cg                 CG and PCG (Sections 1.5, 2.6)
    additive_schwarz   one-level additive Schwarz preconditioner (Sections 1.6, 2.7-2.9)

Section and equation numbers in the comments refer to the report, unless they say "assignment".
"""

import os

# Single-threaded BLAS for python -m solvers.<module> (main.py sets the same before importing numpy).
# This package is imported before its modules import numpy, so the setting takes effect here as well.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
