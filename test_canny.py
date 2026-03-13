import time
import numpy as np
import cv2
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from task1_gaussian.cuda_cpp.canny_wrapper import CannyEdgeDetectCPP
from task1_gaussian.canny_cuda_pytorch import CannyEdgeDetectCUDA

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
VIDEO_PATH = os.path.join(os.path.dirname(__file__), '..', 'test_video.mp4')

KERNEL_SIZE = 5
SIGMA = 1.4
LOW_THRESH = 0.02
HIGH_THRESH = 0.05

canny_torch = CannyEdgeDetectCUDA()
canny_torch.setup(KERNEL_SIZE, SIGMA, LOW_THRESH, HIGH_THRESH)
canny_cpp = CannyEdgeDetectCPP()
canny_cpp.setup(KERNEL_SIZE, SIGMA, LOW_THRESH, HIGH_THRESH)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"video is {frame_width}x{frame_height} at {fps}fps, {total_frames} frames total")

os.makedirs(RESULTS_DIR, exist_ok=True)
out = cv2.VideoWriter(os.path.join(RESULTS_DIR, 'canny_video.mp4'),
                      cv2.VideoWriter_fourcc(*'mp4v'), fps,
                      (frame_width * 3, frame_height + 280))

torch_times = []
cpp_times = []
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # time pytorch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch_edges = canny_torch.run(gray)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    torch_ms = (time.perf_counter() - t0) * 1000
    torch_times.append(torch_ms)

    # time cpp
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    cpp_edges = canny_cpp.run(gray)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cpp_ms = (time.perf_counter() - t0) * 1000
    cpp_times.append(cpp_ms)

    frame_count += 1

    # make the 3 panels
    orig = cv2.cvtColor((gray * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    torch_bgr = cv2.cvtColor((torch_edges * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cpp_bgr = cv2.cvtColor((cpp_edges * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    cv2.putText(orig,      'Original',                     (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (200,200,200), 3, cv2.LINE_AA)
    cv2.putText(torch_bgr, f'PyTorch CUDA  {torch_ms:.1f}ms', (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,200,255),   3, cv2.LINE_AA)
    cv2.putText(cpp_bgr,   f'C++ CUDA  {cpp_ms:.1f}ms',       (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (80,255,80),   3, cv2.LINE_AA)

    top = np.hstack([orig, torch_bgr, cpp_bgr])

    # stats panel
    W = frame_width * 3
    panel = np.full((280, W, 3), (18, 18, 18), dtype=np.uint8)
    cv2.line(panel, (0, 0), (W, 0), (70, 70, 70), 2)

    t_avg = np.mean(torch_times)
    c_avg = np.mean(cpp_times)
    speedup = t_avg / c_avg

    # rolling chart (last 120 frames)
    WINDOW = 120
    t_hist = torch_times[-WINDOW:]
    c_hist = cpp_times[-WINDOW:]
    chart_x, chart_y, chart_w, chart_h = 18, 28, int(W * 0.54), 232

    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), (60,60,60), 1)
    cv2.putText(panel, 'LATENCY (ms) - last 120 frames', (chart_x+2, chart_y-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230,230,230), 1, cv2.LINE_AA)

    if len(t_hist) >= 2:
        vmax = max(max(t_hist), max(c_hist)) * 1.15

        # grid lines
        for frac in (0.25, 0.5, 0.75):
            gy = chart_y + chart_h - int(frac * chart_h)
            cv2.line(panel, (chart_x, gy), (chart_x+chart_w, gy), (60,60,60), 1)
            cv2.putText(panel, f'{frac*vmax:.1f}', (chart_x+4, gy-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60,60,60), 1, cv2.LINE_AA)

        # draw both lines
        for hist, clr in [(t_hist, (0,200,255)), (c_hist, (80,255,80))]:
            padded = ([hist[0]] * (WINDOW - len(hist)) + hist)[-WINDOW:]
            pts = []
            for i, v in enumerate(padded):
                px = chart_x + int(i / (WINDOW-1) * chart_w)
                py = chart_y + chart_h - int((v / vmax) * chart_h)
                py = max(chart_y, min(chart_y+chart_h, py))
                pts.append((px, py))
            cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, clr, 3, cv2.LINE_AA)

        cv2.putText(panel, f'{vmax:.1f}ms', (chart_x+4, chart_y+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60,60,60), 1, cv2.LINE_AA)

    # legend
    lx = chart_x + 16
    ly = chart_y + chart_h - 36
    cv2.line(panel, (lx, ly), (lx+30, ly), (0,200,255), 3, cv2.LINE_AA)
    cv2.putText(panel, 'PyTorch CUDA', (lx+36, ly+6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2, cv2.LINE_AA)
    cv2.line(panel, (lx, ly+26), (lx+30, ly+26), (80,255,80), 3, cv2.LINE_AA)
    cv2.putText(panel, 'C++ CUDA', (lx+36, ly+32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80,255,80), 2, cv2.LINE_AA)

    # avg latency numbers
    sx = chart_x + chart_w + 28
    cv2.putText(panel, 'AVG LATENCY', (sx, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150,150,150), 1, cv2.LINE_AA)
    cv2.putText(panel, f'{t_avg:.2f} ms', (sx, 76),  cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,200,255), 2, cv2.LINE_AA)
    cv2.putText(panel, 'PyTorch',         (sx, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.65,(0,200,255), 1, cv2.LINE_AA)
    cv2.putText(panel, f'{c_avg:.2f} ms', (sx, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (80,255,80), 2, cv2.LINE_AA)
    cv2.putText(panel, 'C++ CUDA',        (sx, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.65,(80,255,80), 1, cv2.LINE_AA)
    cv2.putText(panel, f'{1000/t_avg:.0f} FPS', (sx, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,200,255), 2, cv2.LINE_AA)
    cv2.putText(panel, f'{1000/c_avg:.0f} FPS', (sx, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80,255,80), 2, cv2.LINE_AA)

    # speedup badge
    bx = int(W * 0.78)
    badge_clr = (80,255,80) if speedup >= 1.5 else (0,200,255)
    cv2.rectangle(panel, (bx, 12), (W-16, 268), (35,35,35), -1)
    cv2.rectangle(panel, (bx, 12), (W-16, 268), badge_clr, 2)
    cv2.putText(panel, 'SPEEDUP',        (bx+24, 48),  cv2.FONT_HERSHEY_SIMPLEX, 0.8,  (160,160,160), 1, cv2.LINE_AA)
    cv2.putText(panel, f'{speedup:.2f}x',(bx+16, 160), cv2.FONT_HERSHEY_SIMPLEX, 4.0,  badge_clr,     6, cv2.LINE_AA)
    cv2.putText(panel, 'C++ vs PyTorch', (bx+24, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.7,  (130,130,130), 1, cv2.LINE_AA)

    # frame race
    torch_virtual = int(frame_count * min(1.0, c_avg / t_avg))
    cv2.putText(panel, 'FRAME RACE',           (bx+24, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (130,130,130), 1, cv2.LINE_AA)
    cv2.putText(panel, f'C++    {frame_count}', (bx+24, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.7,  (80,255,80),   2, cv2.LINE_AA)
    cv2.putText(panel, f'Torch  {torch_virtual}',(bx+24, 278), cv2.FONT_HERSHEY_SIMPLEX, 0.7,  (0,200,255),   2, cv2.LINE_AA)

    out.write(np.vstack([top, panel]))

    if frame_count % 30 == 0:
        print(f"frame {frame_count}/{total_frames} - torch={t_avg:.1f}ms cpp={c_avg:.1f}ms speedup={speedup:.2f}x")

cap.release()
out.release()

t_avg = np.mean(torch_times)
c_avg = np.mean(cpp_times)
print(f"\ndone! {frame_count} frames")
print(f"pytorch: {t_avg:.2f}ms ({1000/t_avg:.0f} fps)")
print(f"cpp:     {c_avg:.2f}ms ({1000/c_avg:.0f} fps)")
print(f"speedup: {t_avg/c_avg:.2f}x")