import time
import torch
import timm
from torchvision import datasets
import numpy as np

MODEL_PATH = "best_model.pth"
TRAIN_DIR = "train"  # just used to get class count and grab a few sample images
IMG_SIZE = 224
NUM_WARMUP = 10
NUM_TIMED = 100

def load_model(device):
    # Need num_classes to rebuild the model architecture before loading weights
    dataset = datasets.ImageFolder(TRAIN_DIR)
    num_classes = len(dataset.classes)

    model = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model

def benchmark(device_name):
    device = torch.device(device_name)
    print(f"\n--- Benchmarking on {device_name.upper()} ---")

    model = load_model(device)

    # Dummy input batch (batch size 1, simulating single-image real-time inference)
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)

    # Warmup (important for GPU - first few runs include CUDA init overhead)
    with torch.no_grad():
        for _ in range(NUM_WARMUP):
            _ = model(dummy_input)

    if device_name == "cuda":
        torch.cuda.synchronize()

    # Timed runs
    start = time.time()
    with torch.no_grad():
        for _ in range(NUM_TIMED):
            _ = model(dummy_input)
            if device_name == "cuda":
                torch.cuda.synchronize()
    end = time.time()

    total_time = end - start
    avg_latency_ms = (total_time / NUM_TIMED) * 1000
    fps = NUM_TIMED / total_time

    print(f"Average latency: {avg_latency_ms:.2f} ms/image")
    print(f"Throughput: {fps:.1f} FPS")

    return avg_latency_ms, fps

if __name__ == "__main__":
    results = {}

    if torch.cuda.is_available():
        gpu_latency, gpu_fps = benchmark("cuda")
        results["GPU (RTX 4050)"] = (gpu_latency, gpu_fps)
    else:
        print("CUDA not available, skipping GPU benchmark")

    cpu_latency, cpu_fps = benchmark("cpu")
    results["CPU"] = (cpu_latency, cpu_fps)

    print("\n=== Summary ===")
    for name, (latency, fps) in results.items():
        print(f"{name}: {latency:.2f} ms/image, {fps:.1f} FPS")
        