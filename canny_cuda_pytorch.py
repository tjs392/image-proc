import numpy as np
import torch
import torch.nn.functional as F
import math
from benchmark.interface import GaussianFilterImpl, CUDAUnavailableError
from task1_gaussian.hw2.filters import make_gaussian_kernel


class CannyEdgeDetectCUDA(GaussianFilterImpl):
    @property
    def name(self) -> str:
        return 'CUDA-PyTorch-Canny'

    def setup(self, kernel_size=5, sigma=1.4, low_thresh=0.05, high_thresh=0.15):
        if not torch.cuda.is_available():
            raise CUDAUnavailableError("CUDA is unavailable on this device")
        self._device = torch.device('cuda')

        kern = torch.from_numpy(make_gaussian_kernel(kernel_size, sigma)).float().to(self._device)
        self._gauss = kern.unsqueeze(0).unsqueeze(0)
        self._pad = kernel_size // 2

        self._kx = torch.tensor([[-0.5, 0.0, 0.5]], dtype=torch.float32).reshape(1, 1, 1, 3).to(self._device)
        self._ky = torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.float32).reshape(1, 1, 3, 1).to(self._device)

        self._low = low_thresh
        self._high = high_thresh

    def run(self, image):
        img = torch.from_numpy(image).float().to(self._device).reshape(1, 1, *image.shape)

        # stage 1: gaussian blur
        blurred = F.conv2d(img, self._gauss, padding=self._pad)

        # stage 2: edge detection w/ gradients
        ix = F.conv2d(blurred, self._kx, padding=(0, 1))
        iy = F.conv2d(blurred, self._ky, padding=(1, 0))
        mag = torch.sqrt(ix ** 2 + iy ** 2).squeeze()
        direction = torch.atan2(iy.squeeze(), ix.squeeze())

        # stage 3: non-maximum suppression
        angle = direction.clone()
        angle[angle < 0] += math.pi
        H, W = mag.shape
        nms = torch.zeros_like(mag)

        # need neighbor comparison for the hyster... whatvere
        left  = torch.zeros_like(mag); left[:, 1:]   = mag[:, :-1]
        right = torch.zeros_like(mag); right[:, :-1]  = mag[:, 1:]
        above = torch.zeros_like(mag); above[1:, :]   = mag[:-1, :]
        below = torch.zeros_like(mag); below[:-1, :]  = mag[1:, :]
        top_right    = torch.zeros_like(mag); top_right[1:, :-1]    = mag[:-1, 1:]
        bottom_left  = torch.zeros_like(mag); bottom_left[:-1, 1:]  = mag[1:, :-1]
        top_left     = torch.zeros_like(mag); top_left[1:, 1:]      = mag[:-1, :-1]
        bottom_right = torch.zeros_like(mag); bottom_right[:-1, :-1] = mag[1:, 1:]

        # 0 degrees
        mask = ((angle >= 0) & (angle < math.pi / 8)) | (angle >= 7 * math.pi / 8)
        nms[mask & (mag >= left) & (mag >= right)] = mag[mask & (mag >= left) & (mag >= right)]

        # 45 degrees
        mask = (angle >= math.pi / 8) & (angle < 3 * math.pi / 8)
        nms[mask & (mag >= top_right) & (mag >= bottom_left)] = mag[mask & (mag >= top_right) & (mag >= bottom_left)]

        # 90 degrees
        mask = (angle >= 3 * math.pi / 8) & (angle < 5 * math.pi / 8)
        nms[mask & (mag >= above) & (mag >= below)] = mag[mask & (mag >= above) & (mag >= below)]

        # 135 degrees
        mask = (angle >= 5 * math.pi / 8) & (angle < 7 * math.pi / 8)
        nms[mask & (mag >= top_left) & (mag >= bottom_right)] = mag[mask & (mag >= top_left) & (mag >= bottom_right)]

        #stage 4: hysteresis ting
        strong = nms >= self._high
        weak = (nms >= self._low) & (nms < self._high)

        strong_dilated = F.max_pool2d(
            strong.float().unsqueeze(0).unsqueeze(0),
            kernel_size=3, stride=1, padding=1
        ).squeeze().bool()

        output = torch.zeros_like(mag)
        output[strong] = 1.0
        output[weak & strong_dilated] = 1.0

        return output.cpu().numpy()