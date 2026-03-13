import numpy as np
from benchmark.interface import GaussianFilterImpl
from task1_gaussian.hw2.filters import gaussian_filter


class GaussianFilterCPU(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPU-NumPy'

    def setup(self, kernel_size: int, sigma: float) -> None:
        self._kernel_size = kernel_size
        self._sigma = sigma

    def run(self, image: np.ndarray) -> np.ndarray:
        return gaussian_filter(image.astype(np.float64), self._kernel_size, self._sigma).astype(np.float32)
