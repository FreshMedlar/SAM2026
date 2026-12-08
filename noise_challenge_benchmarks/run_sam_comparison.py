import time
import argparse
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

from sam_model import SAMNet, update_sam_gradients

def one_hot(labels, num_classes=10):
    vec = torch.zeros(len(labels), num_classes, device=labels.device)
    vec.scatter_(1, labels.unsqueeze(1), 1.0)
    return vec

class StandardBPNet(nn.Module):
    def __init__(self, in_features=784, hidden=200, out_features=10, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        dims = [in_features, hidden, hidden, hidden, out_features]
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i+1], bias=False) for i in range(len(dims)-1)
        ])

    def forward(self, x):
        h = x.view(x.shape[0], -1)
        for i in range(len(self.layers) - 1):
            h = F.relu(self.layers[i](h))
        return self.layers[-1](h)

def evaluate(model, dataloader, device):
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

def run_all(epochs=5, batch_size=256, output_dir="results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SAM vs Backprop Comparison on: {device}")
    os.makedirs(output_dir, exist_ok=True)

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root="./data", train=True, download=False, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    summary = {}

    # =======================================================
    # 1. SAM (Synaptic Alignment / NeuroSGD) Training
    # =======================================================
    print("\n" + "=" * 55)
    print("1. SAM (Synaptic Alignment / NeuroSGD) Training")
    print("=" * 55)

    sam_fwd = SAMNet(in_features=784, hidden=200, out_features=10).to(device)
    sam_fb = SAMNet(in_features=784, hidden=200, out_features=10, is_backward=True).to(device)

    opt_fwd = optim.SGD(sam_fwd.parameters(), lr=0.005, momentum=0.9, weight_decay=1e-3)
    opt_fb = optim.SGD(sam_fb.parameters(), lr=0.005, momentum=0.9, weight_decay=1e-3)

    sam_accs, sam_losses, sam_times = [], [], []

    for ep in range(epochs):
        t0 = time.time()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            y_oh = one_hot(y, 10)

            opt_fwd.zero_grad()
            opt_fb.zero_grad()

            # Forward pass
            out1 = sam_fwd(X)
            out1.retain_grad()
            loss = F.cross_entropy(out1, y)
            loss.backward()

            # Top error signal O
            O = out1.grad.detach()

            # Feedback projection through Net2
            _ = sam_fb.backproj(O)

            # Apply SAM V-matrix modulated gradient updates
            update_sam_gradients(sam_fwd, sam_fb, lr_w=1.0, lr_v=1.0, lr_w_prime=0.2, lr_v_prime=4.0)

            # Clip gradient norms for numerical stability
            torch.nn.utils.clip_grad_norm_(sam_fwd.parameters(), 10.0)
            torch.nn.utils.clip_grad_norm_(sam_fb.parameters(), 10.0)

            opt_fwd.step()
            opt_fb.step()

        ep_time = time.time() - t0
        test_loss, test_acc = evaluate(sam_fwd, test_loader, device)
        sam_times.append(ep_time)
        sam_losses.append(test_loss)
        sam_accs.append(test_acc)
        print(f"SAM Epoch {ep+1:02d} | Time: {ep_time:.2f}s | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

    summary["sam"] = {
        "final_acc": sam_accs[-1],
        "final_loss": sam_losses[-1],
        "avg_epoch_time": np.mean(sam_times),
        "description": "SAM (Synaptic Alignment / NeuroSGD) with learnable V modulation matrices"
    }

    # =======================================================
    # 2. Standard Backpropagation with SGD (Reference)
    # =======================================================
    print("\n" + "=" * 55)
    print("2. Standard Backpropagation with SGD")
    print("=" * 55)

    bp_net = StandardBPNet(in_features=784, hidden=200, out_features=10).to(device)
    opt = optim.SGD(bp_net.parameters(), lr=0.08, momentum=0.9)
    bp_accs, bp_losses, bp_times = [], [], []

    for ep in range(epochs):
        t0 = time.time()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            out = bp_net(X)
            loss = F.cross_entropy(out, y)
            loss.backward()
            opt.step()

        ep_time = time.time() - t0
        test_loss, test_acc = evaluate(bp_net, test_loader, device)
        bp_times.append(ep_time)
        bp_losses.append(test_loss)
        bp_accs.append(test_acc)
        print(f"BP Epoch {ep+1:02d} | Time: {ep_time:.2f}s | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

    summary["standard_bp"] = {
        "final_acc": bp_accs[-1],
        "final_loss": bp_losses[-1],
        "avg_epoch_time": np.mean(bp_times),
        "description": "Standard PyTorch Backpropagation with SGD"
    }

    # Save results
    with open(os.path.join(output_dir, "sam_comparison_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    # Plot Comparison Curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), bp_accs, 'o-', label="Standard BP (SGD)", color="#1f77b4", lw=2)
    plt.plot(range(1, epochs + 1), sam_accs, '^-', label="SAM (Synaptic Alignment)", color="#2ca02c", lw=2)
    plt.title("Test Accuracy (%) vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), bp_losses, 'o-', label="Standard BP (SGD)", color="#1f77b4", lw=2)
    plt.plot(range(1, epochs + 1), sam_losses, '^-', label="SAM (Synaptic Alignment)", color="#2ca02c", lw=2)
    plt.title("Test Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.tight_layout()
    chart_file = os.path.join(output_dir, "sam_vs_bp.png")
    plt.savefig(chart_file, dpi=200)
    plt.close()

    print(f"\nAll SAM vs BP comparisons completed!")
    print(f"Summary JSON: {os.path.join(output_dir, 'sam_comparison_summary.json')}")
    print(f"Plot saved: {chart_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    run_all(epochs=args.epochs, batch_size=args.batch_size, output_dir=args.output_dir)
