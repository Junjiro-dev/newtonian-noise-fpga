"""Newtonian-noise cancellation on a simulated FPGA."""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
# Multithreaded TF CPU kernels make training differ between runs even when seeded;
# one thread is repeatable and, for this small MLP, faster.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
