#include <cuda_runtime.h>
#include <cudnn.h>
#include <map>
#include <tuple>

// static so we don't have to keep creating the handle
static cudnnHandle_t cudnn_handle = nullptr;
static std::map<std::tuple<int,int,int>, cudnnConvolutionFwdAlgo_t> algo_cache;

extern "C" void gaussian_cudnn_filter(
    float* host_input, float* host_output,
    int height, int width,
    float* host_kernel, int kernel_size)
{
    if (!cudnn_handle)
        cudnnCreate(&cudnn_handle);

    int img_bytes = height * width * sizeof(float);
    int ker_bytes = kernel_size * kernel_size * sizeof(float);

    float *d_input, *d_output, *d_kernel;
    cudaMalloc(&d_input, img_bytes);
    cudaMalloc(&d_output, img_bytes);
    cudaMalloc(&d_kernel, ker_bytes);

    cudaMemcpy(d_input, host_input, img_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, host_kernel, ker_bytes, cudaMemcpyHostToDevice);

    // setup descriptors to pass into cudnnConvolutionForward later (basically setting up params). We need those so that cudnnConvolutionForward can internally figure out the best algorithm to use based on tensor shapes
    cudnnTensorDescriptor_t input_desc, output_desc;
    cudnnFilterDescriptor_t filter_desc;
    cudnnConvolutionDescriptor_t conv_desc;

    cudnnCreateTensorDescriptor(&input_desc);
    cudnnCreateTensorDescriptor(&output_desc);
    cudnnCreateFilterDescriptor(&filter_desc);
    cudnnCreateConvolutionDescriptor(&conv_desc);

    // NCHW: batch=1, channels=1, H, W, this is similar to what I did in CUDA Pytorch
    cudnnSetTensor4dDescriptor(input_desc,  CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, height, width);
    cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, height, width);
    cudnnSetFilter4dDescriptor(filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, 1, 1, kernel_size, kernel_size);

    int pad = kernel_size / 2;
    cudnnSetConvolution2dDescriptor(conv_desc,
        pad, pad,   // padding h, w
        1, 1,       // stride h, w (basically how much the kernel move per step, so we're dealing pixel by pixel, if stride is 2 then result is half size)
        1, 1,       // dilation h, w (basically mean don't add extra gap in between the pixels, so result stay same size)
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);

    // cache algorithm per (height, width, kernel_size) — search once, reuse across calls
    auto key = std::make_tuple(height, width, kernel_size);
    cudnnConvolutionFwdAlgo_t algo;
    auto it = algo_cache.find(key);
    if (it != algo_cache.end()) {
        algo = it->second;
    } else {
        int returned_algo_count;
        cudnnConvolutionFwdAlgoPerf_t algo_perf;
        cudnnGetConvolutionForwardAlgorithm_v7(cudnn_handle,
            input_desc, filter_desc, conv_desc, output_desc,
            1, &returned_algo_count, &algo_perf);
        algo = algo_perf.algo;
        algo_cache[key] = algo;
    }

    // allocate workspace cuDNN needs internally
    // because depends on which algorithm cuDNN picks, it
    // would need temporary GPU memory to store intermediate reusults
    size_t workspace_bytes = 0;
    cudnnGetConvolutionForwardWorkspaceSize(cudnn_handle,
        input_desc, filter_desc, conv_desc, output_desc,
        algo, &workspace_bytes);

    void* d_workspace = nullptr;
    if (workspace_bytes > 0)
        cudaMalloc(&d_workspace, workspace_bytes);

    // run convolution
    // alpha = 1 and beta = 0 basically m4eans output = 1*conv(input) + 0*output
    float alpha = 1.0f, beta = 0.0f;
    cudnnConvolutionForward(cudnn_handle,
        &alpha,
        input_desc,  d_input,
        filter_desc, d_kernel,
        conv_desc, algo,
        d_workspace, workspace_bytes,
        &beta,
        output_desc, d_output);

    cudaMemcpy(host_output, d_output, img_bytes, cudaMemcpyDeviceToHost);

    // cleanup
    if (d_workspace) cudaFree(d_workspace);
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);

    cudnnDestroyTensorDescriptor(input_desc);
    cudnnDestroyTensorDescriptor(output_desc);
    cudnnDestroyFilterDescriptor(filter_desc);
    cudnnDestroyConvolutionDescriptor(conv_desc);
}

extern "C" void gaussian_cudnn_cleanup()
{
    if (cudnn_handle) {
        cudnnDestroy(cudnn_handle);
        cudnn_handle = nullptr;
    }
    algo_cache.clear();
}
