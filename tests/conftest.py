"""Test setup: the GPU must never be touched by the test suite.

The variables are set before torch is imported anywhere, so the ROCm runtime
sees no devices at all. ROCm 10 rejects "-1"; an empty list means "no devices".
"""

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
