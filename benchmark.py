"""
YOLOv11 推理基准测试脚本
测试各模型的推理速度（FPS）、显存占用、延迟分布
"""

import sys
import os
import time
import argparse
from pathlib import Path

import torch
import numpy as np
from ultralytics import YOLO

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def benchmark_model(model_path, device='cuda', img_size=640, warmup=10, iterations=100,
                    fp16=True, batch_size=1):
    """对单个模型进行基准测试"""
    print(f"\n{'='*60}")
    print(f"Benchmark: {Path(model_path).name}")
    print(f"Device: {device}, Size: {img_size}, FP16: {fp16}, Batch: {batch_size}")
    print(f"{'='*60}")

    if not os.path.exists(model_path):
        print(f"  SKIP: model not found at {model_path}")
        return None

    try:
        model = YOLO(model_path)
        model.to(device)
    except Exception as e:
        print(f"  ERROR loading model: {e}")
        return None

    # 创建随机输入（用 numpy 数组，走 ultralytics 标准推理管线）
    dummy = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)

    # 预热
    print(f"  Warming up ({warmup} iterations)...")
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(dummy, device=device, verbose=False, half=fp16 and device == 'cuda')

    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    # 基准测试
    latencies = []
    print(f"  Running ({iterations} iterations)...")
    for i in range(iterations):
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            _ = model(dummy, device=device, verbose=False, half=fp16 and device == 'cuda')

        if device == 'cuda':
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)  # ms

        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{iterations}...")

    latencies = np.array(latencies)
    avg = float(np.mean(latencies))
    std = float(np.std(latencies))
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))
    fps = 1000.0 / avg * batch_size

    result = {
        'model': Path(model_path).name,
        'device': device,
        'img_size': img_size,
        'fp16': fp16,
        'batch': batch_size,
        'latency_avg_ms': round(avg, 2),
        'latency_std_ms': round(std, 2),
        'latency_p50_ms': round(p50, 2),
        'latency_p95_ms': round(p95, 2),
        'latency_p99_ms': round(p99, 2),
        'fps': round(fps, 1),
    }

    if device == 'cuda':
        result['memory_mb'] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)

    print(f"\n  Results:")
    print(f"    Latency (avg): {avg:.2f} ms  (std: {std:.2f})")
    print(f"    Latency (p50): {p50:.2f} ms")
    print(f"    Latency (p95): {p95:.2f} ms")
    print(f"    Latency (p99): {p99:.2f} ms")
    print(f"    FPS:          {fps:.1f}")
    if 'memory_mb' in result:
        print(f"    GPU Memory:   {result['memory_mb']:.1f} MB")

    del model
    if device == 'cuda':
        torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser(description="YOLOv11 Inference Benchmark")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        choices=['cpu', 'cuda'])
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--fp16', action='store_true', default=True)
    parser.add_argument('--no-fp16', dest='fp16', action='store_false')
    parser.add_argument('--model-dir', default='models')
    parser.add_argument('--models', nargs='*', default=None,
                        help='Specific models to benchmark (e.g., yolo11n yolo11s)')
    parser.add_argument('--export-csv', default=None,
                        help='Export results to CSV file')
    args = parser.parse_args()

    # 查找模型
    models_dir = Path(args.model_dir)
    if not models_dir.exists():
        print(f"Models directory not found: {models_dir}")
        return

    if args.models:
        model_files = [models_dir / (m + '.pt') for m in args.models]
    else:
        model_files = sorted(models_dir.glob('yolo11*.pt'))

    if not model_files:
        print("No models found!")
        return

    print(f"\n{'#'*60}")
    print(f"YOLOv11 Benchmark Suite")
    print(f"Models: {[p.name for p in model_files]}")
    print(f"Device: {args.device}  |  Image Size: {args.img_size}  |  FP16: {args.fp16}")
    print(f"Warmup: {args.warmup}  |  Iterations: {args.iterations}")
    print(f"{'#'*60}")

    results = []
    for mp in model_files:
        r = benchmark_model(
            str(mp),
            device=args.device,
            img_size=args.img_size,
            warmup=args.warmup,
            iterations=args.iterations,
            fp16=args.fp16,
        )
        if r:
            results.append(r)

    # 汇总表
    if results:
        print(f"\n{'='*80}")
        print(f"{'Model':<25s} {'FPS':>8s} {'Avg(ms)':>9s} {'P95(ms)':>9s} {'GPU Mem':>8s}")
        print(f"{'-'*80}")
        for r in results:
            mem = f"{r.get('memory_mb', 'N/A')} MB" if 'memory_mb' in r else 'N/A'
            print(f"{r['model']:<25s} {r['fps']:>8.1f} {r['latency_avg_ms']:>9.2f} "
                  f"{r['latency_p95_ms']:>9.2f} {mem:>8s}")
        print(f"{'='*80}")

        if args.export_csv:
            import csv
            if results:
                keys = results[0].keys()
                with open(args.export_csv, 'w', newline='') as f:
                    dw = csv.DictWriter(f, fieldnames=keys)
                    dw.writeheader()
                    dw.writerows(results)
                print(f"\nResults exported to: {args.export_csv}")


if __name__ == '__main__':
    main()
