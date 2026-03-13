import ctypes
import os
import numpy as np
from benchmark.interface import GaussianFilterImpl

_SO_PATH = os.path.join(os.path.dirname(__file__), 'canny.so')

def _load_lib():
    lib = ctypes.CDLL(_SO_PATH)
    lib.canny_edge_detect.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
    ]
    lib.canny_edge_detect.restype = None
    lib.canny_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.canny_init.restype = None
    lib.canny_cleanup.argtypes = []
    lib.canny_cleanup.restype = None
    return lib

def _make_gaussian_2d(kernel_size, sigma):
    half = kernel_size // 2
    x, y = np.mgrid[-half:half + 1, -half:half + 1]
    kern = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return (kern / kern.sum()).astype(np.float32)

def _ptr(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

class CannyEdgeDetectCPP(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPP-CUDA-Canny'

    def setup(self, kernel_size=5, sigma=1.4, low_thresh=0.05, high_thresh=0.15):
        self._lib = _load_lib()
        self._K = kernel_size
        self._kernel = _make_gaussian_2d(kernel_size, sigma)
        self._low = low_thresh
        self._high = high_thresh

    def run(self, image):
        img = np.ascontiguousarray(image, dtype=np.float32)
        H, W = img.shape
        out = np.empty_like(img)
        self._lib.canny_edge_detect(
            _ptr(img), _ptr(out), H, W,
            _ptr(self._kernel), self._K,
            self._low, self._high)
        return out

    def __del__(self):
        if hasattr(self, '_lib'):
            self._lib.canny_cleanup()