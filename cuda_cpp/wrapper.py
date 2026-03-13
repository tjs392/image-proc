"""
Wrapper for the compiled C++ CUDA Gaussian filter (gaussian.so).

Teammates:
  1. Implement gaussian_filter() in gaussian.cu
  2. Run `make` in this directory
  3. Fill in the setup() and run() methods below to call the compiled kernel via ctypes.
"""
import ctypes
import os
import numpy as np
from benchmark.interface import GaussianFilterImpl

_SO_PATH = os.path.join(os.path.dirname(__file__), 'gaussian.so')


def _load_lib():
    lib = ctypes.CDLL(_SO_PATH)
    lib.gaussian_filter.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.gaussian_filter_naive.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]

    lib.gaussian_filter.restype = None
    lib.gaussian_filter_naive.restype = None

    lib.gaussian_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.gaussian_init.restype = None
    lib.gaussian_cleanup.argtypes = []
    lib.gaussian_cleanup.restype = None
    return lib


def _make_gaussian_2d(kernel_size, sigma):
    half = kernel_size // 2
    x, y = np.mgrid[-half:half + 1, -half:half + 1]
    kern = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return (kern / kern.sum()).astype(np.float32)


def _ptr(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class GaussianFilterCPP(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPP-CUDA-Optimized'

    def setup(self, kernel_size, sigma):
        self._lib = _load_lib()
        self._K = kernel_size
        self._kernel = _make_gaussian_2d(kernel_size, sigma)

    def run(self, image):
        img = np.ascontiguousarray(image, dtype=np.float32)
        H, W = img.shape
        out = np.empty_like(img)
        self._lib.gaussian_filter(_ptr(img), _ptr(out), H, W, _ptr(self._kernel), self._K)
        return out

    def __del__(self):
        if hasattr(self, '_lib'):
            self._lib.gaussian_cleanup()

class GaussianEdgePipelineCPP(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPP-CUDA-Pipeline'

    def setup(self, kernel_size, sigma):
        self._lib = _load_lib()
        self._lib.gaussian_then_edge_detect.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ]
        self._lib.gaussian_then_edge_detect.restype = None
        self._K = kernel_size
        self._kernel = _make_gaussian_2d(kernel_size, sigma)

    def run(self, image):
        img = np.ascontiguousarray(image, dtype=np.float32)
        H, W = img.shape
        out = np.empty_like(img)
        self._lib.gaussian_then_edge_detect(_ptr(img), _ptr(out), H, W, _ptr(self._kernel), self._K)
        return out

    def __del__(self):
        if hasattr(self, '_lib'):
            self._lib.gaussian_cleanup()


class GaussianFilterCPPNaive(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPP-CUDA-Naive'

    def setup(self, kernel_size, sigma):
        self._lib = _load_lib()
        self._K = kernel_size
        self._kernel = _make_gaussian_2d(kernel_size, sigma) 
    
    def run(self, image):
        img = np.ascontiguousarray(image, dtype=np.float32)
        H, W = img.shape
        out = np.empty_like(img)
        self._lib.gaussian_filter_naive(_ptr(img), _ptr(out), H, W, _ptr(self._kernel), self._K)
        return out

_CUDNN_SO_PATH = os.path.join(os.path.dirname(__file__), 'gaussian_cudnn.so')


def _load_cudnn_lib():
    lib = ctypes.CDLL(_CUDNN_SO_PATH)
    lib.gaussian_cudnn_filter.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.gaussian_cudnn_filter.restype = None
    lib.gaussian_cudnn_cleanup.argtypes = []
    lib.gaussian_cudnn_cleanup.restype = None
    return lib


class GaussianFilterCPPcDNN(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPP-CUDA-cuDNN'

    def setup(self, kernel_size, sigma):
        self._lib = _load_cudnn_lib()
        self._K = kernel_size
        self._kernel = _make_gaussian_2d(kernel_size, sigma)

    def run(self, image):
        img = np.ascontiguousarray(image, dtype=np.float32)
        H, W = img.shape
        out = np.empty_like(img)
        self._lib.gaussian_cudnn_filter(_ptr(img), _ptr(out), H, W, _ptr(self._kernel), self._K)
        return out

    def __del__(self):
        if hasattr(self, '_lib'):
            self._lib.gaussian_cleanup()
            self._lib.gaussian_cudnn_cleanup()
