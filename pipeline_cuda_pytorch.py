import numpy as np
import torch
import torch.nn.functional as F
from benchmark.interface import GaussianFilterImpl


class GaussianEdgePipelineCUDA(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CUDA-PyTorch-Pipeline'

    def setup(self, kernel_size, sigma):
        # this for the gaussian kernel
        half = kernel_size // 2
        x, y = torch.meshgrid(
            torch.arange(-half, half + 1, dtype=torch.float32),
            torch.arange(-half, half + 1, dtype=torch.float32),
            indexing='ij'
        )
        kern = torch.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
        kern = kern / kern.sum()
        self._gauss_kernel = kern.reshape(1, 1, kernel_size, kernel_size).cuda()
        self._pad = half

        # this for the edge detection kernels
        self._kx = torch.tensor([[-0.5, 0.0, 0.5]], dtype=torch.float32).reshape(1, 1, 1, 3).cuda()
        self._ky = torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.float32).reshape(1, 1, 3, 1).cuda()

    def run(self, image):
        # one move to the gpu
        img = torch.from_numpy(image).float().cuda().reshape(1, 1, *image.shape)

        # gaussian stuff should stay on the gpu
        blurred = F.conv2d(img, self._gauss_kernel, padding=self._pad)

        #dont do cpu round trip here cause its still on theg pu
        ix = F.conv2d(blurred, self._kx, padding=(0, 1))
        iy = F.conv2d(blurred, self._ky, padding=(1, 0))
        magnitude = torch.sqrt(ix ** 2 + iy ** 2)

        # one copy back this is the latency
        return magnitude.squeeze().cpu().numpy()