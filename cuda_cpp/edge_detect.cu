#include <cuda_runtime.h>
#include <stdio.h>

#define TILE_WIDTH 32
#define TILE_HEIGHT 32
#define PIN_THRESHOLD (512 * 512 * sizeof(float))

static float *gpu_input = NULL;
static float *gpu_output = NULL;
static int gpu_buf_size = 0;
static cudaStream_t cuda_stream = 0;

extern "C" void edge_detect_init(int height, int width)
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

extern "C" void edge_detect_cleanup()
{
    if (gpu_input)    { cudaFree(gpu_input);            gpu_input = NULL; }
    if (gpu_output)   { cudaFree(gpu_output);           gpu_output = NULL; }
    if (cuda_stream)  { cudaStreamDestroy(cuda_stream); cuda_stream = 0; }
    gpu_buf_size = 0;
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

extern "C" void edge_detect_filter(
    float* host_input, float* host_output,
    int height, int width)
{
    int img_bytes = height * width * sizeof(float);
    int should_pin = img_bytes >= PIN_THRESHOLD;

    edge_detect_init(height, width);

    if (should_pin) {
        cudaHostRegister(host_input, img_bytes, cudaHostRegisterDefault);
        cudaHostRegister(host_output, img_bytes, cudaHostRegisterDefault);
    }

    cudaMemcpyAsync(gpu_input, host_input, img_bytes, cudaMemcpyHostToDevice, cuda_stream);

    dim3 threads_per_block(TILE_WIDTH, TILE_HEIGHT);
    dim3 num_blocks((width + TILE_WIDTH - 1) / TILE_WIDTH,
                    (height + TILE_HEIGHT - 1) / TILE_HEIGHT);
    int shared_mem_bytes = (TILE_WIDTH + 2) * (TILE_HEIGHT + 2) * sizeof(float);

    edge_detect_kernel<<<num_blocks, threads_per_block, shared_mem_bytes, cuda_stream>>>(
        gpu_input, gpu_output, height, width);

    cudaMemcpyAsync(host_output, gpu_output, img_bytes, cudaMemcpyDeviceToHost, cuda_stream);
    cudaStreamSynchronize(cuda_stream);

    if (should_pin) {
        cudaHostUnregister(host_input);
        cudaHostUnregister(host_output);
    }
}