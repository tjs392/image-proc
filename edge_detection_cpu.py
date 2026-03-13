import numpy as np
from benchmark.interface import GaussianFilterImpl
from task1_gaussian.hw2.filters import convolve

class EdgeDetectionCPU(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CPU-EdgeDetect'

    def setup(self, kernel_size=None, sigma=None):
        self._kx = 0.5 * np.array([[-1, 0, 1]], dtype=np.float64)
        self._ky = 0.5 * np.array([[-1], [0], [1]], dtype=np.float64)

    def run(self, image):
        img = image.astype(np.float64)
        ix = convolve(img, self._kx)
        iy = convolve(img, self._ky)
        return np.sqrt(ix ** 2 + iy ** 2).astype(np.float32)