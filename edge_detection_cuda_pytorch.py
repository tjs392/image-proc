import numpy as np
import torch
import torch.nn.functional as F
from benchmark.interface import GaussianFilterImpl

class EdgeDetectionCUDA(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CUDA-PyTorch-EdgeDetect'

    def setup(self, kernel_size=None, sigma=None):
        self._kx = torch.tensor([[-0.5, 0.0, 0.5]], dtype=torch.float32).reshape(1, 1, 1, 3).cuda()
        self._ky = torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.float32).reshape(1, 1, 3, 1).cuda()

    def run(self, image):
        img = torch.from_numpy(image).float().cuda().reshape(1, 1, *image.shape)

        ix = F.conv2d(img, self._kx, padding=(0, 1))
        iy = F.conv2d(img, self._ky, padding=(1, 0))

        magnitude = torch.sqrt(ix ** 2 + iy ** 2)

        return magnitude.squeeze().cpu().numpy()