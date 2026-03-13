#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

#define MAX_KERNEL_SIZE 15
#define TILE_WIDTH 32
#define TILE_HEIGHT 32
#define PIN_THRESHOLD (512 * 512 * sizeof(float))

__constant__ float const_kernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];

static float *gpu_input = NULL;
static float *gpu_blurred = NULL;
static float *gpu_grad_mag = NULL;
static float *gpu_grad_dir = NULL;
static float *gpu_nms = NULL;
static float *gpu_output = NULL;
static int gpu_buf_size = 0;
static cudaStream_t cuda_stream = 0;

/*

canny edge detectin:
https://en.wikipedia.org/wiki/Canny_edge_detector

*/
extern "C" void canny_init(int height, int width)
{
    int num_bytes = height * width * sizeof(float);
    if (num_bytes > gpu_buf_size) {
        if (gpu_input)    cudaFree(gpu_input);
        if (gpu_blurred)  cudaFree(gpu_blurred);
        if (gpu_grad_mag) cudaFree(gpu_grad_mag);
        if (gpu_grad_dir) cudaFree(gpu_grad_dir);
        if (gpu_nms)      cudaFree(gpu_nms);
        if (gpu_output)   cudaFree(gpu_output);
        cudaMalloc(&gpu_input, num_bytes);
        cudaMalloc(&gpu_blurred, num_bytes);
        cudaMalloc(&gpu_grad_mag, num_bytes);
        cudaMalloc(&gpu_grad_dir, num_bytes);
        cudaMalloc(&gpu_nms, num_bytes);
        cudaMalloc(&gpu_output, num_bytes);
        gpu_buf_size = num_bytes;
    }
    if (!cuda_stream) cudaStreamCreate(&cuda_stream);
}

extern "C" void canny_cleanup()
{
    if (gpu_input)    { cudaFree(gpu_input);    gpu_input = NULL; }
    if (gpu_blurred)  { cudaFree(gpu_blurred);  gpu_blurred = NULL; }
    if (gpu_grad_mag) { cudaFree(gpu_grad_mag); gpu_grad_mag = NULL; }
    if (gpu_grad_dir) { cudaFree(gpu_grad_dir); gpu_grad_dir = NULL; }
    if (gpu_nms)      { cudaFree(gpu_nms);      gpu_nms = NULL; }
    if (gpu_output)   { cudaFree(gpu_output);   gpu_output = NULL; }
    if (cuda_stream)  { cudaStreamDestroy(cuda_stream); cuda_stream = 0; }
    gpu_buf_size = 0;
}

// stage 1 is the gaussian blur
// just copying over the code from gaussian.cu
__global__ void gaussian_blur_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int height, int width, int kernel_size)
{
    int radius = kernel_size / 2;
    extern __shared__ float tile[];
    int tile_width  = TILE_WIDTH  + 2 * radius;
    int tile_height = TILE_HEIGHT + 2 * radius;

    int col = blockIdx.x * TILE_WIDTH  + threadIdx.x;
    int row = blockIdx.y * TILE_HEIGHT + threadIdx.y;
    int tile_start_col = blockIdx.x * TILE_WIDTH  - radius;
    int tile_start_row = blockIdx.y * TILE_HEIGHT - radius;

    for (int local_row = threadIdx.y; local_row < tile_height; local_row += blockDim.y) {
        for (int local_col = threadIdx.x; local_col < tile_width; local_col += blockDim.x) {
            int img_row = min(max(tile_start_row + local_row, 0), height - 1);
            int img_col = min(max(tile_start_col + local_col, 0), width - 1);
            tile[local_row * tile_width + local_col] = input[img_row * width + img_col];
        }
    }
    __syncthreads();

    if (row >= height || col >= width) return;

    float result = 0.0f;
    #pragma unroll
    for (int i = 0; i < kernel_size; i++)
        #pragma unroll
        for (int j = 0; j < kernel_size; j++)
            result += tile[(threadIdx.y + i) * tile_width + (threadIdx.x + j)]
                      * const_kernel[i * kernel_size + j];

    output[row * width + col] = result;
}

// stage 2: same as edge_detect_kernel but also outputs gradient direction
__global__ void gradient_kernel(
    const float* __restrict__ input,
    float*       __restrict__ magnitude,
    float*       __restrict__ direction,
    int height, int width)
{
    extern __shared__ float tile[];
    int tile_width = TILE_WIDTH + 2;
    int tile_height = TILE_HEIGHT + 2;

    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;
    int row = blockIdx.y * TILE_HEIGHT + threadIdx.y;
    int tile_start_col = blockIdx.x * TILE_WIDTH - 1;
    int tile_start_row = blockIdx.y * TILE_HEIGHT - 1;

    for (int local_row = threadIdx.y; local_row < tile_height; local_row += blockDim.y) {
        for (int local_col = threadIdx.x; local_col < tile_width; local_col += blockDim.x) {
            int img_row = min(max(tile_start_row + local_row, 0), height - 1);
            int img_col = min(max(tile_start_col + local_col, 0), width - 1);
            tile[local_row * tile_width + local_col] = input[img_row * width + img_col];
        }
    }
    __syncthreads();

    if (row >= height || col >= width) return;

    int sy = threadIdx.y + 1;
    int sx = threadIdx.x + 1;

    float ix = 0.5f * (tile[sy * tile_width + (sx + 1)] - tile[sy * tile_width + (sx - 1)]);
    float iy = 0.5f * (tile[(sy + 1) * tile_width + sx] - tile[(sy - 1) * tile_width + sx]);

    magnitude[row * width + col] = sqrtf(ix * ix + iy * iy);
    direction[row * width + col] = atan2f(iy, ix);
}

// stage 3: look for all the edges and make them thinned down to 1 pixel
__global__ void nms_kernel(
    const float* __restrict__ magnitude,
    const float* __restrict__ direction,
    float*       __restrict__ output,
    int height, int width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height || col >= width) return;

    if (row == 0 || row == height - 1 || col == 0 || col == width - 1) {
        output[row * width + col] = 0.0f;
        return;
    }

    float mag = magnitude[row * width + col];
    float angle = direction[row * width + col];
    if (angle < 0) angle += M_PI;

    float n1, n2;

    if ((angle >= 0 && angle < M_PI / 8) || (angle >= 7 * M_PI / 8)) {
        n1 = magnitude[row * width + (col - 1)];
        n2 = magnitude[row * width + (col + 1)];
    } else if (angle >= M_PI / 8 && angle < 3 * M_PI / 8) {
        n1 = magnitude[(row - 1) * width + (col + 1)];
        n2 = magnitude[(row + 1) * width + (col - 1)];
    } else if (angle >= 3 * M_PI / 8 && angle < 5 * M_PI / 8) {
        n1 = magnitude[(row - 1) * width + col];
        n2 = magnitude[(row + 1) * width + col];
    } else {
        n1 = magnitude[(row - 1) * width + (col - 1)];
        n2 = magnitude[(row + 1) * width + (col + 1)];
    }

    if (mag >= n1 && mag >= n2)
        output[row * width + col] = mag;
    else
        output[row * width + col] = 0.0f;
}

// stage 4: keep strong edges, keep weak edges only if connected to strong
__global__ void hysteresis_kernel(
    const float* __restrict__ nms,
    float*       __restrict__ output,
    int height, int width,
    float low_thresh, float high_thresh)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height || col >= width) return;

    float val = nms[row * width + col];

    if (val >= high_thresh) {
        output[row * width + col] = 1.0f;
    } else if (val >= low_thresh) {
        int connected = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int ny = row + dy;
                int nx = col + dx;
                if (ny >= 0 && ny < height && nx >= 0 && nx < width) {
                    if (nms[ny * width + nx] >= high_thresh)
                        connected = 1;
                }
            }
        }
        output[row * width + col] = connected ? 1.0f : 0.0f;
    } else {
        output[row * width + col] = 0.0f;
    }
}

// full pipeline: all 4 stages, one transfer in, one transfer out
extern "C" void canny_edge_detect(
    float* host_input, float* host_output,
    int height, int width,
    float* host_kernel, int kernel_size,
    float low_thresh, float high_thresh)
{
    int img_bytes = height * width * sizeof(float);
    int should_pin = img_bytes >= PIN_THRESHOLD;

    canny_init(height, width);
    cudaMemcpyToSymbol(const_kernel, host_kernel, kernel_size * kernel_size * sizeof(float));

    if (should_pin) {
        cudaHostRegister(host_input, img_bytes, cudaHostRegisterDefault);
        cudaHostRegister(host_output, img_bytes, cudaHostRegisterDefault);
    }

    cudaMemcpyAsync(gpu_input, host_input, img_bytes, cudaMemcpyHostToDevice, cuda_stream);

    dim3 threads(TILE_WIDTH, TILE_HEIGHT);
    dim3 blocks((width + TILE_WIDTH - 1) / TILE_WIDTH,
                (height + TILE_HEIGHT - 1) / TILE_HEIGHT);

    // stage 1: gaussian blur
    int radius = kernel_size / 2;
    int smem_gauss = (TILE_WIDTH + 2 * radius) * (TILE_HEIGHT + 2 * radius) * sizeof(float);
    gaussian_blur_kernel<<<blocks, threads, smem_gauss, cuda_stream>>>(
        gpu_input, gpu_blurred, height, width, kernel_size);

    // stage 2: gradient magnitude + direction
    int smem_grad = (TILE_WIDTH + 2) * (TILE_HEIGHT + 2) * sizeof(float);
    gradient_kernel<<<blocks, threads, smem_grad, cuda_stream>>>(
        gpu_blurred, gpu_grad_mag, gpu_grad_dir, height, width);

    // stage 3: non-maximum suppression
    nms_kernel<<<blocks, threads, 0, cuda_stream>>>(
        gpu_grad_mag, gpu_grad_dir, gpu_nms, height, width);

    // stage 4: hysteresis thresholding
    hysteresis_kernel<<<blocks, threads, 0, cuda_stream>>>(
        gpu_nms, gpu_output, height, width, low_thresh, high_thresh);

    cudaMemcpyAsync(host_output, gpu_output, img_bytes, cudaMemcpyDeviceToHost, cuda_stream);
    cudaStreamSynchronize(cuda_stream);

    if (should_pin) {
        cudaHostUnregister(host_input);
        cudaHostUnregister(host_output);
    }
}