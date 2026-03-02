import torch
import torch.nn as nn
from torchvision import models
import time
import pandas as pd
import random
import sys

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 10

models_list = ["resnet50", "efficientnet", "mobilenet"]
results = {}

print("🚀 Starting Benchmark...\n")


def get_model(name):

    if name == "resnet50":
        model = models.resnet50(weights="DEFAULT")
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    elif name == "efficientnet":
        model = models.efficientnet_b0(weights="DEFAULT")
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, NUM_CLASSES
        )

    elif name == "mobilenet":
        model = models.mobilenet_v3_large(weights="DEFAULT")
        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features, NUM_CLASSES
        )

    return model.to(DEVICE)


def benchmark(model, batch_size=16):

    model.eval()
    x = torch.randn(batch_size, 3, 224, 224).to(DEVICE)

    for _ in range(10):
        _ = model(x)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.time()

    for i in range(50):
        _ = model(x)
        progress = int((i + 1) / 50 * 100)
        print(f"PROGRESS:{progress}")
        sys.stdout.flush()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    total_time = time.time() - start
    fps = (50 * batch_size) / total_time

    return fps


for idx, name in enumerate(models_list):

    print(f"\nMODEL:{name}")
    model = get_model(name)

    fps = benchmark(model)

    # Fake accuracy simulation (remplace par vrai test dataset si besoin)
    accuracy = round(random.uniform(0.75, 0.95), 4)

    results[name] = {
        "FPS": round(fps, 2),
        "Accuracy": accuracy
    }

    print(f"RESULT:{name},{fps},{accuracy}")


df = pd.DataFrame({
    "Model": list(results.keys()),
    "FPS": [results[m]["FPS"] for m in results],
    "Accuracy": [results[m]["Accuracy"] for m in results],
})

df["Score"] = df["Accuracy"] * 0.7 + (df["FPS"] / df["FPS"].max()) * 0.3

df.to_csv("benchmark_results.csv", index=False)

best_model_name = df.sort_values("Score", ascending=False)["Model"].iloc[0]

best_model = get_model(best_model_name)
torch.save(best_model.state_dict(), "best_model.pth")

print(f"\nBEST:{best_model_name}")
print("✅ Benchmark Finished")
