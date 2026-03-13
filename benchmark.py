"""Task 1 benchmark entry point: Gaussian filter + Edge Detection (CPU vs CUDA vs C++ CUDA)."""
import os

import pandas as pd

from benchmark.config import (
    GAUSSIAN_KERNEL_SIZES, GAUSSIAN_SIGMA, IMAGE_SIZES,
)
from benchmark.runner import run_task1
from benchmark.visualize import (
    plot_task1_runtime_vs_size, plot_speedup, print_summary_table,
)
from task1_gaussian.cpu_numpy import GaussianFilterCPU
from task1_gaussian.cuda_pytorch import GaussianFilterCUDANaive, GaussianFilterCUDAConv
from task1_gaussian.cuda_cpp.wrapper import GaussianFilterCPP, GaussianFilterCPPNaive, GaussianFilterCPPcDNN, GaussianEdgePipelineCPP
from task1_gaussian.edge_detection_cpu import EdgeDetectionCPU
from task1_gaussian.edge_detection_cuda_pytorch import EdgeDetectionCUDA
from task1_gaussian.cuda_cpp.edge_detection_wrapper import EdgeDetectionCPP
from task1_gaussian.pipeline_cuda_pytorch import GaussianEdgePipelineCUDA

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')


def run(save_results: bool = True) -> pd.DataFrame:
    print("\n[Task 1] Gaussian Filter Benchmark")
    print(f"  Image sizes:  {IMAGE_SIZES}")
    print(f"  Kernel sizes: {GAUSSIAN_KERNEL_SIZES}")
    print(f"  Sigma:        {GAUSSIAN_SIGMA}")

    implementations = [
        # GaussianFilterCPU(),
        # GaussianFilterCUDANaive(),
        GaussianFilterCUDAConv(),
                       GaussianFilterCPPNaive(),
        GaussianFilterCPP(), GaussianFilterCPPcDNN(),
    ]

    df = run_task1(implementations, IMAGE_SIZES, GAUSSIAN_KERNEL_SIZES, GAUSSIAN_SIGMA)

    if save_results:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        csv_path = os.path.join(RESULTS_DIR, 'task1_results.csv')
        df.to_csv(csv_path, index=False)
        print(f"\n  Results saved to: {csv_path}")

    print_summary_table(df[['implementation', 'image_size', 'kernel_size', 'mean_ms', 'status']],
                        'Task 1 Results')

    # Plots — use middle kernel size for runtime chart
    mid_kernel = GAUSSIAN_KERNEL_SIZES[len(GAUSSIAN_KERNEL_SIZES) // 2]
    plot_task1_runtime_vs_size(df, kernel_size=mid_kernel)
    plot_speedup(df, task='task1', group_col='image_size', cpu_impl_name='CPU-NumPy')

    # --- Edge Detection ---
    print("\n[Task 1] Edge Detection Benchmark")
    print(f"  Image sizes: {IMAGE_SIZES}")

    edge_implementations = [
        # EdgeDetectionCPU(),
        EdgeDetectionCUDA(),
        EdgeDetectionCPP(),
    ]

    df_edge = run_task1(edge_implementations, IMAGE_SIZES, [3], sigma=1.0)

    if save_results:
        csv_path = os.path.join(RESULTS_DIR, 'edge_detect_results.csv')
        df_edge.to_csv(csv_path, index=False)
        print(f"\n  Results saved to: {csv_path}")

    print_summary_table(
        df_edge[['implementation', 'image_size', 'mean_ms', 'status']],
        'Edge Detection Results')

    # --- Pipeline: Gaussian + Edge Detection fused on GPU ---
    print("\n[Task 1] Pipeline Benchmark (Gaussian + Edge Detection)")
    print(f"  Image sizes:  {IMAGE_SIZES}")
    print(f"  Kernel sizes: {GAUSSIAN_KERNEL_SIZES}")

    # gaussian across all kernel sizes
    df_gauss = run_task1([GaussianFilterCPP()], IMAGE_SIZES, GAUSSIAN_KERNEL_SIZES, GAUSSIAN_SIGMA)

    # edge detect only once — doesn't use kernel size
    df_edge_pipe = run_task1([EdgeDetectionCPP()], IMAGE_SIZES, [3], sigma=1.0)

    # pipeline across all kernel sizes (gaussian part uses them)
    df_pipe = run_task1([GaussianEdgePipelineCPP()], IMAGE_SIZES, GAUSSIAN_KERNEL_SIZES, GAUSSIAN_SIGMA)

    df_torch_pipe = run_task1([GaussianEdgePipelineCUDA()], IMAGE_SIZES, GAUSSIAN_KERNEL_SIZES, GAUSSIAN_SIGMA)

    df_pipeline = pd.concat([df_gauss, df_edge_pipe, df_pipe, df_torch_pipe], ignore_index=True)

    if save_results:
        csv_path = os.path.join(RESULTS_DIR, 'pipeline_results.csv')
        df_pipeline.to_csv(csv_path, index=False)
        print(f"\n  Results saved to: {csv_path}")

    print_summary_table(
        df_pipeline[['implementation', 'image_size', 'kernel_size', 'mean_ms', 'status']],
        'Pipeline Results')

    return df


if __name__ == '__main__':
    run()