import numpy as np
import torch
import torch.nn.functional as F
from benchmark.interface import GaussianFilterImpl, CUDAUnavailableError
from task1_gaussian.hw2.filters import make_gaussian_kernel

class GaussianFilterCUDANaive(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CUDA-PyTorch Naive'

    def setup(self, kernel_size: int, sigma: float) -> None:
        if not torch.cuda.is_available():
            raise CUDAUnavailableError("CUDA is unavailable on this device")
        self._device = torch.device('cuda')
        # turn ndarray into tensor and send to GPU
        self._kernel = torch.from_numpy(make_gaussian_kernel(kernel_size, sigma)).float().to(self._device)
        self._kernel_size = kernel_size
        self._padding = kernel_size // 2

    def run(self, image: np.ndarray) -> np.ndarray:
        # move image into GPU
        x = torch.from_numpy(image).to(self._device)
        # add 2 extra dimensions in the front to match shape of unfold function
        x = x.unsqueeze(0).unsqueeze(0)
        patches = F.unfold(x, kernel_size=self._kernel_size, padding=self._padding)
        #patches shape: [1, K*K, H*W], each column is the K*K neighborhood cells around a pixel 

        #flatten kernel shape [K, K] -> [1, K*K, 1]
        kernel_flat = self._kernel.view(-1)
        kernel_flat = kernel_flat.unsqueeze(0).unsqueeze(-1)

        output = (patches * kernel_flat).sum(dim=1) 
        H, W = image.shape
        # change shape from [1, H*W] -> [H, W]
        output = output.view(H, W)
        return output.cpu().numpy()
        

class GaussianFilterCUDAConv(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CUDA-PyTorch Optimized using PyTorch Conv2d'

    def setup(self, kernel_size: int, sigma: float) -> None:
        if not torch.cuda.is_available():
            raise CUDAUnavailableError("CUDA is unavailable on this device")
        self._device = torch.device('cuda')
        # turn ndarray into tensor and send to GPU
        self._kernel = torch.from_numpy(make_gaussian_kernel(kernel_size, sigma)).float().to(self._device)
        self._padding = kernel_size // 2

    def run(self, image: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(image).to(self._device)
        x = x.unsqueeze(0).unsqueeze(0)
        
        conv_kernel = self._kernel.unsqueeze(0).unsqueeze(0)
        return F.conv2d(x, conv_kernel, padding=self._padding).squeeze().cpu().numpy()