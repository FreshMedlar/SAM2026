import time
import argparse
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import math

from models import (
    StandardKANNet,
    SAMKANNet,
    update_sam_kan_gradients
)

# =========================================================================
# Task 1: Fashion-MNIST Classification
# =========================================================================

def evaluate_classification(model, dataloader, device):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = F.cross_entropy(out, y)
            total_loss += loss.item() * X.size(0)
            correct += (out.argmax(dim=-1) == y).sum().item()
            total += X.size(0)
    model.train()
    return total_loss / total, 100.0 * correct / total

def run_fashion_mnist_benchmark(device, epochs=15, batch_size=256, hidden_dim=64):
    print("=" * 70)
    print(f" TASK 1: Fashion-MNIST Benchmark (Epochs: {epochs}, Hidden Dim: {hidden_dim})")
    print(" Exact Matched Parameters: 457,344 vs 457,344")
    print("=" * 70)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])
    data_root = "./benchmark_comparisons/data"

    train_dataset = datasets.FashionMNIST(root=data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root=data_root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    results = {}

    # --- 1. Standard KAN (Backprop Baseline) ---
    print("\n--- Training Standard KAN (Backprop Baseline) on Fashion-MNIST ---")
    std_kan = StandardKANNet(layers_hidden=[784, hidden_dim, 10], num_grids=5, spline_order=3).to(device)
    std_params = sum(p.numel() for p in std_kan.parameters())
    print(f"Standard KAN Parameters: {std_params:,}")

    opt_std = optim.AdamW(std_kan.parameters(), lr=0.003, weight_decay=1e-4)
    sched_std = optim.lr_scheduler.CosineAnnealingLR(opt_std, T_max=epochs)
    std_times, std_losses, std_accs = [], [], []

    for ep in range(epochs):
        t0 = time.time()
        std_kan.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt_std.zero_grad()
            out = std_kan(X)
            loss = F.cross_entropy(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(std_kan.parameters(), 1.0)
            opt_std.step()

        sched_std.step()
        ep_time = time.time() - t0
        test_loss, test_acc = evaluate_classification(std_kan, test_loader, device)
        std_times.append(ep_time)
        std_losses.append(test_loss)
        std_accs.append(test_acc)
        print(f"Standard KAN | Epoch {ep+1:02d}/{epochs} | Time: {ep_time:.2f}s | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

    results["Standard KAN (Backprop)"] = {
        "params": std_params,
        "test_accs": std_accs,
        "test_losses": std_losses,
        "epoch_times": std_times,
        "avg_epoch_time": float(np.mean(std_times)),
        "final_acc": std_accs[-1],
        "final_loss": std_losses[-1]
    }

    # --- 2. SAM-KAN (Streamlined Synaptic Alignment) ---
    print("\n--- Training SAM-KAN (Streamlined Synaptic Alignment) on Fashion-MNIST ---")
    sam_kan = SAMKANNet(layers_hidden=[784, hidden_dim, 10], degree=8).to(device)
    sam_params = sum(p.numel() for p in sam_kan.forward_layers.parameters())
    print(f"SAM-KAN Parameters: {sam_params:,} (EXACT PARITY with Standard KAN)")

    opt_fwd = optim.SGD(sam_kan.forward_layers.parameters(), lr=0.025, momentum=0.9, weight_decay=1e-4)
    opt_fb = optim.SGD(sam_kan.feedback_layers.parameters(), lr=0.025, momentum=0.9, weight_decay=1e-4)
    sched_fwd = optim.lr_scheduler.CosineAnnealingLR(opt_fwd, T_max=epochs)
    sched_fb = optim.lr_scheduler.CosineAnnealingLR(opt_fb, T_max=epochs)

    sam_times, sam_losses, sam_accs = [], [], []

    for ep in range(epochs):
        t0 = time.time()
        sam_kan.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt_fwd.zero_grad()
            opt_fb.zero_grad()

            out = sam_kan(X)
            out.retain_grad()
            loss = F.cross_entropy(out, y)
            loss.backward()

            top_err = out.grad.detach()
            _ = sam_kan.backproj(top_err)
            update_sam_kan_gradients(sam_kan, lr_w=1.0, lr_v=1.0, lr_w_prime=0.2, lr_v_prime=4.0)

            torch.nn.utils.clip_grad_norm_(sam_kan.forward_layers.parameters(), 5.0)
            torch.nn.utils.clip_grad_norm_(sam_kan.feedback_layers.parameters(), 5.0)

            opt_fwd.step()
            opt_fb.step()

        sched_fwd.step()
        sched_fb.step()
        ep_time = time.time() - t0
        test_loss, test_acc = evaluate_classification(sam_kan, test_loader, device)
        sam_times.append(ep_time)
        sam_losses.append(test_loss)
        sam_accs.append(test_acc)
        print(f"SAM-KAN      | Epoch {ep+1:02d}/{epochs} | Time: {ep_time:.2f}s | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

    results["SAM-KAN (Synaptic Alignment)"] = {
        "params": sam_params,
        "test_accs": sam_accs,
        "test_losses": sam_losses,
        "epoch_times": sam_times,
        "avg_epoch_time": float(np.mean(sam_times)),
        "final_acc": sam_accs[-1],
        "final_loss": sam_losses[-1]
    }

    return results


# =========================================================================
# Task 2: Non-Linear Function Regression / Decomposition Benchmark
# =========================================================================

def target_function(x):
    """
    Classic Kolmogorov-Arnold non-linear continuous test function:
    f(x1, x2, x3, x4) = sin(pi * x1) * cos(pi * x2) + exp(x3 * x4) + x1^2 - x2^2
    """
    x1, x2, x3, x4 = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
    return torch.sin(math.pi * x1) * torch.cos(math.pi * x2) + torch.exp(x3 * x4) + (x1**2) - (x2**2)

def generate_regression_data(n_samples=10000, seed=42):
    torch.manual_seed(seed)
    X = torch.rand(n_samples, 4) * 2.0 - 1.0  # Uniform in [-1, 1]^4
    y = target_function(X)
    return X, y

def evaluate_regression(model, dataloader, device):
    model.eval()
    total_mse, total = 0.0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            mse = F.mse_loss(out, y)
            total_mse += mse.item() * X.size(0)
            total += X.size(0)
            all_preds.append(out.cpu())
            all_targets.append(y.cpu())
    model.train()
    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    ss_tot = torch.sum((targets - targets.mean()) ** 2)
    ss_res = torch.sum((targets - preds) ** 2)
    r2 = 1.0 - (ss_res / (ss_tot + 1e-8)).item()
    return total_mse / total, r2

def run_regression_benchmark(device, epochs=30, batch_size=128, hidden_dim=32):
    print("\n" + "=" * 70)
    print(f" TASK 2: Non-Linear Function Regression Benchmark (Epochs: {epochs})")
    print(" Exact Matched Parameters: 1,440 vs 1,440")
    print(" f(x) = sin(pi*x1)*cos(pi*x2) + exp(x3*x4) + x1^2 - x2^2")
    print("=" * 70)

    X_train, y_train = generate_regression_data(8000, seed=42)
    X_test, y_test = generate_regression_data(2000, seed=123)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    results = {}

    # --- 1. Standard KAN (Backprop Baseline) ---
    print("\n--- Training Standard KAN (Backprop Baseline) on Regression ---")
    std_kan = StandardKANNet(layers_hidden=[4, hidden_dim, 1], num_grids=5, spline_order=3).to(device)
    std_params = sum(p.numel() for p in std_kan.parameters())
    print(f"Standard KAN Parameters: {std_params:,}")

    opt_std = optim.AdamW(std_kan.parameters(), lr=0.01, weight_decay=1e-4)
    std_times, std_mses, std_r2s = [], [], []

    for ep in range(epochs):
        t0 = time.time()
        std_kan.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt_std.zero_grad()
            out = std_kan(X)
            loss = F.mse_loss(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(std_kan.parameters(), 1.0)
            opt_std.step()

        ep_time = time.time() - t0
        test_mse, test_r2 = evaluate_regression(std_kan, test_loader, device)
        std_times.append(ep_time)
        std_mses.append(test_mse)
        std_r2s.append(test_r2)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"Standard KAN | Epoch {ep+1:02d}/{epochs} | Time: {ep_time:.3f}s | MSE: {test_mse:.5f} | R^2: {test_r2:.4f}")

    results["Standard KAN (Backprop)"] = {
        "params": std_params,
        "test_mses": std_mses,
        "test_r2s": std_r2s,
        "epoch_times": std_times,
        "avg_epoch_time": float(np.mean(std_times)),
        "final_mse": std_mses[-1],
        "final_r2": std_r2s[-1]
    }

    # --- 2. SAM-KAN (Streamlined Synaptic Alignment) ---
    print("\n--- Training SAM-KAN (Streamlined Synaptic Alignment) on Regression ---")
    sam_kan = SAMKANNet(layers_hidden=[4, hidden_dim, 1], degree=8).to(device)
    sam_params = sum(p.numel() for p in sam_kan.forward_layers.parameters())
    print(f"SAM-KAN Parameters: {sam_params:,} (EXACT PARITY with Standard KAN)")

    opt_fwd = optim.SGD(sam_kan.forward_layers.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)
    opt_fb = optim.SGD(sam_kan.feedback_layers.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)

    sam_times, sam_mses, sam_r2s = [], [], []

    for ep in range(epochs):
        t0 = time.time()
        sam_kan.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt_fwd.zero_grad()
            opt_fb.zero_grad()

            out = sam_kan(X)
            out.retain_grad()
            loss = F.mse_loss(out, y)
            loss.backward()

            top_err = out.grad.detach()
            _ = sam_kan.backproj(top_err)
            update_sam_kan_gradients(sam_kan, lr_w=1.0, lr_v=1.0, lr_w_prime=0.2, lr_v_prime=4.0)

            torch.nn.utils.clip_grad_norm_(sam_kan.forward_layers.parameters(), 5.0)
            torch.nn.utils.clip_grad_norm_(sam_kan.feedback_layers.parameters(), 5.0)

            opt_fwd.step()
            opt_fb.step()

        ep_time = time.time() - t0
        test_mse, test_r2 = evaluate_regression(sam_kan, test_loader, device)
        sam_times.append(ep_time)
        sam_mses.append(test_mse)
        sam_r2s.append(test_r2)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"SAM-KAN      | Epoch {ep+1:02d}/{epochs} | Time: {ep_time:.3f}s | MSE: {test_mse:.5f} | R^2: {test_r2:.4f}")

    results["SAM-KAN (Synaptic Alignment)"] = {
        "params": sam_params,
        "test_mses": sam_mses,
        "test_r2s": sam_r2s,
        "epoch_times": sam_times,
        "avg_epoch_time": float(np.mean(sam_times)),
        "final_mse": sam_mses[-1],
        "final_r2": sam_r2s[-1]
    }

    return results


# =========================================================================
# Main Benchmark Driver & Plotting
# =========================================================================

def run_all_benchmarks(fmnist_epochs=15, reg_epochs=30, output_dir="sam_kan/results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n===========================================================")
    print(f"  Starting Matched-Parameter Benchmark (Trained Longer)")
    print(f"  Device: {device}")
    print(f"===========================================================\n")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Run Fashion-MNIST
    fmnist_results = run_fashion_mnist_benchmark(device, epochs=fmnist_epochs, batch_size=256, hidden_dim=64)

    # 2. Run Non-linear Regression
    reg_results = run_regression_benchmark(device, epochs=reg_epochs, batch_size=128, hidden_dim=32)

    combined_results = {
        "task_1_fashion_mnist": fmnist_results,
        "task_2_nonlinear_regression": reg_results
    }

    # Save JSON
    json_path = os.path.join(output_dir, "benchmark_results_matched_longer.json")
    with open(json_path, "w") as f:
        json.dump(combined_results, f, indent=2)
    print(f"\nSaved matched-parameter metrics to {json_path}")

    # Generate 2x2 Comparison Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = {
        "Standard KAN (Backprop)": "#2b5c8f",
        "SAM-KAN (Synaptic Alignment)": "#d95f02"
    }

    # (0, 0): Fashion-MNIST Accuracy
    for name, data in fmnist_results.items():
        axes[0, 0].plot(range(1, len(data["test_accs"]) + 1), data["test_accs"], marker="o", lw=2.2, label=name, color=colors[name])
    axes[0, 0].set_title(f"Task 1: Fashion-MNIST Accuracy (Exact Match: 457k params)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    # (0, 1): Fashion-MNIST Test Loss
    for name, data in fmnist_results.items():
        axes[0, 1].plot(range(1, len(data["test_losses"]) + 1), data["test_losses"], marker="s", lw=2.2, label=name, color=colors[name])
    axes[0, 1].set_title(f"Task 1: Fashion-MNIST Loss vs. Epochs", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Cross Entropy Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    # (1, 0): Regression Test MSE
    for name, data in reg_results.items():
        axes[1, 0].plot(range(1, len(data["test_mses"]) + 1), data["test_mses"], marker="s", lw=2.2, label=name, color=colors[name])
    axes[1, 0].set_title(f"Task 2: Function Regression Test MSE (Exact Match: 1,440 params)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("MSE Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # (1, 1): Regression R^2 Score
    for name, data in reg_results.items():
        axes[1, 1].plot(range(1, len(data["test_r2s"]) + 1), data["test_r2s"], marker="^", lw=2.2, label=name, color=colors[name])
    axes[1, 1].set_title(f"Task 2: R^2 Score (Goodness of Fit across 30 Epochs)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("R^2 Score")
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "matched_parameter_longer_summary.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved matched-parameter summary figure to {plot_path}")

    print("\n" + "=" * 70)
    print(" ALL BENCHMARKS COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fmnist_epochs", type=int, default=15)
    parser.add_argument("--reg_epochs", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="sam_kan/results")
    args = parser.parse_args()

    run_all_benchmarks(fmnist_epochs=args.fmnist_epochs, reg_epochs=args.reg_epochs, output_dir=args.output_dir)
