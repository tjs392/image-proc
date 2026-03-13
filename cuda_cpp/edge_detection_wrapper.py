import ctypes
import os
import numpy as np
from benchmark.interface import GaussianFilterImpl

_SO_PATH = os.path.join(os.path.dirname(__file__), 'edge_detect.so')


def _load_lib():
    lib = ctypes.CDLL(_SO_PATH)
    lib.edge_detect_filter.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int,
    ]
    lib.edge_detect_filter.restype = None
    lib.edge_detect_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.edge_detect_init.restype = None
    lib.edge_detect_cleanup.argtypes = []
    lib.edge_detect_cleanup.restype = None
    return lib


def _ptr(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class EdgeDetectionCPP(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPP-CUDA-EdgeDetect'

    def setup(self, kernel_size=None, sigma=None):
        self._lib = _load_lib()

    def run(self, image):
        img = np.ascontiguousarray(image, dtype=np.float32)
        H, W = img.shape
        out = np.empty_like(img)
        self._lib.edge_detect_filter(_ptr(img), _ptr(out), H, W)
        return out

    def __del__(self):
        if hasattr(self, '_lib'):
            self._lib.edge_detect_cleanup()