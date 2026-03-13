/*
 * gaussian.cu — Custom CUDA Gaussian filter kernel
 *
 * Compile with:
 *   make
 * or manually:
 *   nvcc -shared -fPIC -o gaussian.so gaussian.cu -lcudart
 */
#include <cuda_runtime.h>
#include <stdio.h>

#define MAX_KERNEL_SIZE 15
#define TILE_WIDTH 32
#define TILE_HEIGHT 32
#define THREAD_PER_BLOCK 16
#define PIN_THRESHOLD (512 * 512 * sizeof(float))

// gaussian kernel weights stored in constant memory for fast access
__constant__ float const_kernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];

// gpu bufferss! for no realloc on each call
static float *gpu_input = NULL;
static float *gpu_output = NULL;
static int gpu_buf_size = 0;
static cudaStream_t cuda_stream = 0;

// ado the allocation of the gpu buffers
extern "C" void gaussian_init(int height, int width)
{
    int num_bytes = height * width * sizeof(float);
    if (num_bytes > gpu_buf_size) {
        if (gpu_input)  cudaFree(gpu_input);
        if (gpu_output) cudaFree(gpu_output);
        cudaMalloc(&gpu_input, num_bytes);
        cudaMalloc(&gpu_output, num_bytes);
        gpu_buf_size = num_bytes;
    }
    if (!cuda_stream) cudaStreamCreate(&cuda_stream);
}

// easy cleanup
extern "C" void gaussian_cleanup()
{
    if (gpu_input)    { cudaFree(gpu_input);          gpu_input = NULL; }
    if (gpu_output)   { cudaFree(gpu_output);         gpu_output = NULL; }
    if (cuda_stream)  { cudaStreamDestroy(cuda_stream); cuda_stream = 0; }
    gpu_buf_size = 0;
}

// each thread computes one output pixel
// the block loads a tile & a  border into shared memory first
__global__ void gaussian_shared_mem_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int height, int width, int kernel_size)
{
    int radius = kernel_size / 2;

    // this is the shared mem tile it's the block size + border on each side for neighbor access
    extern __shared__ float tile[];
    int tile_width  = TILE_WIDTH  + 2 * radius;
    int tile_height = TILE_HEIGHT + 2 * radius;

    // da output pixel
    int col = blockIdx.x * TILE_WIDTH  + threadIdx.x;
    int row = blockIdx.y * TILE_HEIGHT + threadIdx.y;

    // top left corner of itle
    int tile_start_col = blockIdx.x * TILE_WIDTH  - radius;
    int tile_start_row = blockIdx.y * TILE_HEIGHT - radius;

    // use each thread to load
    for (int local_row = threadIdx.y; local_row < tile_height; local_row += blockDim.y) {
        for (int local_col = threadIdx.x; local_col < tile_width; local_col += blockDim.x) {
            int img_row = min(max(tile_start_row + local_row, 0), height - 1);
            int img_col = min(max(tile_start_col + local_col, 0), width - 1);
            tile[local_row * tile_width + local_col] = input[img_row * width + img_col];
        }
    }
    __syncthreads();

    if (row >= height || col >= width) return;

    // convole with unroll
    float result = 0.0f;
    #pragma unroll
    for (int i = 0; i < kernel_size; i++)
        #pragma unroll
        for (int j = 0; j < kernel_size; j++)
            result += tile[(threadIdx.y + i) * tile_width + (threadIdx.x + j)]
                      * const_kernel[i * kernel_size + j];

    output[row * width + col] = result;
}

// called from python ***** this can be optimizd maybe bypass?
// copies image to gpu, runs the kernel, copies result back
// 2 copies... TODO look into
extern "C" void gaussian_filter(
    float* host_input, float* host_output,
    int height, int width,
    float* host_kernel, int kernel_size)
{
    int img_bytes = height * width * sizeof(float);
    int should_pin = img_bytes >= PIN_THRESHOLD;

    gaussian_init(height, width);

    cudaMemcpyToSymbol(const_kernel, host_kernel, kernel_size * kernel_size * sizeof(float));

    if (should_pin) {
        cudaHostRegister(host_input, img_bytes, cudaHostRegisterDefault);
        cudaHostRegister(host_output, img_bytes, cudaHostRegisterDefault);
    }

    // copy input image to gpu
    cudaMemcpyAsync(gpu_input, host_input, img_bytes, cudaMemcpyHostToDevice, cuda_stream);

    // figure out how many thread blocks we need
    dim3 threads_per_block(TILE_WIDTH, TILE_HEIGHT);
    dim3 num_blocks((width + TILE_WIDTH - 1) / TILE_WIDTH,
                    (height + TILE_HEIGHT - 1) / TILE_HEIGHT);

    // how much shared memory this block needs
    int radius = kernel_size / 2;
    int shared_mem_bytes = (TILE_WIDTH + 2 * radius) * (TILE_HEIGHT + 2 * radius) * sizeof(float);

    // this isthe running
    gaussian_shared_mem_kernel<<<num_blocks, threads_per_block, shared_mem_bytes, cuda_stream>>>(
        gpu_input, gpu_output, height, width, kernel_size);

    cudaMemcpyAsync(host_output, gpu_output, img_bytes, cudaMemcpyDeviceToHost, cuda_stream);
    cudaStreamSynchronize(cuda_stream);

    if (should_pin) {
        cudaHostUnregister(host_input);
        cudaHostUnregister(host_output);
    }
}

__global__ void gaussian_naive_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    const float* __restrict__ kernel,
    int height, int width, int kernel_size
) {
    int col = blockIdx.x * THREAD_PER_BLOCK + threadIdx.x;
    int row = blockIdx.y * THREAD_PER_BLOCK + threadIdx.y;
    if (row >= height || col >= width) return;

    int radius = kernel_size / 2;

    for (int i = -radius; i <= radius; i++) {
        for (int j = -radius; j <= radius; j++) {
            if (row + i < 0 || col + j < 0 || row + i >= height || col + j >= width)
                continue;
            output[row * width + col] += input[(row + i) * width + (col + j)] * kernel[(i + radius) * kernel_size + (j + radius)];
        }
    }
}

extern "C" void gaussian_filter_naive(
    float* host_input, float* host_output,
    int height, int width,
    float* host_kernel, int kernel_size
) {
    int img_bytes = height * width * sizeof(float);
    int conv_kernel_bytes = kernel_size * kernel_size * sizeof(float);
    float *naive_gpu_input, *naive_gpu_output, *naive_gpu_conv_kernel; 

    cudaMalloc(&naive_gpu_input, img_bytes);
    cudaMalloc(&naive_gpu_output, img_bytes);
    cudaMalloc(&naive_gpu_conv_kernel, conv_kernel_bytes);

    cudaMemcpy(naive_gpu_input, host_input, img_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(naive_gpu_conv_kernel, host_kernel, conv_kernel_bytes, cudaMemcpyHostToDevice);

    cudaMemset(naive_gpu_output, 0, img_bytes);

    dim3 threads_per_block(THREAD_PER_BLOCK, THREAD_PER_BLOCK);
    dim3 num_blocks((width + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK, 
                    (height + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK);
    gaussian_naive_kernel<<<num_blocks, threads_per_block>>>(
        naive_gpu_input, naive_gpu_output, naive_gpu_conv_kernel, height, width, kernel_size
    ); 
    cudaDeviceSynchronize();

    cudaMemcpy(host_output, naive_gpu_output, img_bytes, cudaMemcpyDeviceToHost);

    cudaFree(naive_gpu_input);
    cudaFree(naive_gpu_output);
    cudaFree(naive_gpu_conv_kernel);
}

__global__ void edge_detect_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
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

    output[row * width + col] = sqrtf(ix * ix + iy * iy);
}

extern "C" void gaussian_then_edge_detect(
    float* host_input, float* host_output,
    int height, int width,
    float* host_kernel, int kernel_size)
{
    int img_bytes = height * width * sizeof(float);
    int should_pin = img_bytes >= PIN_THRESHOLD;

    gaussian_init(height, width);
    cudaMemcpyToSymbol(const_kernel, host_kernel, kernel_size * kernel_size * sizeof(float));

    if (should_pin) {
        cudaHostRegister(host_input, img_bytes, cudaHostRegisterDefault);
        cudaHostRegister(host_output, img_bytes, cudaHostRegisterDefault);
    }

    // one copy in
    cudaMemcpyAsync(gpu_input, host_input, img_bytes, cudaMemcpyHostToDevice, cuda_stream);

    // gaussian: gpu_input -> gpu_output
    dim3 threads_per_block(TILE_WIDTH, TILE_HEIGHT);
    dim3 num_blocks((width + TILE_WIDTH - 1) / TILE_WIDTH,
                    (height + TILE_HEIGHT - 1) / TILE_HEIGHT);
    int radius = kernel_size / 2;
    int shared_gauss = (TILE_WIDTH + 2 * radius) * (TILE_HEIGHT + 2 * radius) * sizeof(float);

    gaussian_shared_mem_kernel<<<num_blocks, threads_per_block, shared_gauss, cuda_stream>>>(
        gpu_input, gpu_output, height, width, kernel_size);

    // edge detect: gpu_output -> gpu_input (reuse buffer, no memcpy! :D:D:D:DD 
    int shared_edge = (TILE_WIDTH + 2) * (TILE_HEIGHT + 2) * sizeof(float);

    edge_detect_kernel<<<num_blocks, threads_per_block, shared_edge, cuda_stream>>>(
        gpu_output, gpu_input, height, width);

    // one copy out
    cudaMemcpyAsync(host_output, gpu_input, img_bytes, cudaMemcpyDeviceToHost, cuda_stream);
    cudaStreamSynchronize(cuda_stream);

    if (should_pin) {
        cudaHostUnregister(host_input);
        cudaHostUnregister(host_output);
    }
}