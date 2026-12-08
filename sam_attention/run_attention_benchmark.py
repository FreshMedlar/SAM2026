import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import os

from sam_attention_model import SAMTransformerBlock, SAMLinear

class SAMLanguageModel(nn.Module):
    """
    Decoder-only Language Model built with SAM Attention and MLP blocks.
    """
    def __init__(self, vocab_size=64, d_model=128, n_heads=4, n_layers=2, max_len=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        
        self.blocks = nn.ModuleList([
            SAMTransformerBlock(d_model=d_model, n_heads=n_heads, d_mlp=d_model * 2)
            for _ in range(n_layers)
        ])
        
        self.head = SAMLinear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
            
        logits = self.head(x)
        return logits

    def backward_sam(self, delta_logits, lr_w=1.0, lr_v=2.0):
        # 1. Backproject through LM head
        d_x = self.head.update_gradients(delta_logits, lr_w=lr_w, lr_v_prime=lr_v)
        
        # 2. Backproject through SAM Transformer blocks in reverse
        for block in reversed(self.blocks):
            d_x = block.backward_sam(d_x, lr_w=lr_w, lr_v=lr_v)
            
        return d_x


class StandardBPTransformer(nn.Module):
    """
    Equivalent standard PyTorch Transformer baseline trained with Autograd.
    """
    def __init__(self, vocab_size=64, d_model=128, n_heads=4, n_layers=2, max_len=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="relu", batch_first=True, norm_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        h = self.transformer(x, mask=causal_mask, is_causal=True)
        return self.head(h)


def generate_synthetic_data(num_samples=2000, seq_len=32, vocab_size=64):
    """
    Generates synthetic sequential data with associative repeating token patterns.
    """
    data = torch.randint(0, vocab_size // 2, (num_samples, seq_len))
    # Add dependency: token at t+1 is correlated with token at t
    for t in range(1, seq_len):
        data[:, t] = (data[:, t - 1] * 3 + 7) % vocab_size
    return data


def run_attention_benchmark(epochs=10, batch_size=32, output_dir="results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SAM Attention vs Standard BP Benchmark on: {device}")
    os.makedirs(output_dir, exist_ok=True)

    vocab_size = 64
    seq_len = 32
    d_model = 128
    n_heads = 4
    n_layers = 2

    # Data
    torch.manual_seed(42)
    train_data = generate_synthetic_data(num_samples=3200, seq_len=seq_len, vocab_size=vocab_size)
    test_data = generate_synthetic_data(num_samples=640, seq_len=seq_len, vocab_size=vocab_size)

    # 1. SAM Transformer Model
    print("\n" + "=" * 55)
    print("1. Training SAM Self-Attention Transformer")
    print("=" * 55)
    torch.manual_seed(42)
    sam_model = SAMLanguageModel(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers).to(device)
    # SAM update rule is formulated for SGD with momentum
    opt_sam = optim.SGD(sam_model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    sam_losses = []
    sam_times = []

    for ep in range(epochs):
        t0 = time.time()
        sam_model.train()
        total_loss = 0.0
        batches = 0

        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size].to(device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            opt_sam.zero_grad()
            logits = sam_model(inputs)

            # Evaluate cross-entropy error at the output
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
            
            # Forward error vector: dLoss / dLogits = softmax(logits) - one_hot(targets)
            probs = F.softmax(logits, dim=-1)
            targets_oh = F.one_hot(targets, vocab_size).float()
            delta_logits = (probs - targets_oh) / inputs.shape[0]

            # Route error through SAM attention feedback pass
            sam_model.backward_sam(delta_logits, lr_w=1.0, lr_v=0.1)

            torch.nn.utils.clip_grad_norm_(sam_model.parameters(), 1.0)
            opt_sam.step()

            total_loss += loss.item()
            batches += 1

        ep_time = time.time() - t0
        avg_loss = total_loss / batches
        sam_losses.append(avg_loss)
        sam_times.append(ep_time)
        print(f"SAM Attn Epoch {ep+1:02d}/{epochs} | Time: {ep_time:.2f}s | Train Loss: {avg_loss:.4f}")

    # 2. Standard Backpropagation Transformer
    print("\n" + "=" * 55)
    print("2. Training Standard BP Transformer (Autograd)")
    print("=" * 55)
    torch.manual_seed(42)
    bp_model = StandardBPTransformer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers).to(device)
    opt_bp = optim.AdamW(bp_model.parameters(), lr=1e-3, weight_decay=1e-2)

    bp_losses = []
    bp_times = []

    for ep in range(epochs):
        t0 = time.time()
        bp_model.train()
        total_loss = 0.0
        batches = 0

        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size].to(device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            opt_bp.zero_grad()
            logits = bp_model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
            loss.backward()

            torch.nn.utils.clip_grad_norm_(bp_model.parameters(), 1.0)
            opt_bp.step()

            total_loss += loss.item()
            batches += 1

        ep_time = time.time() - t0
        avg_loss = total_loss / batches
        bp_losses.append(avg_loss)
        bp_times.append(ep_time)
        print(f"BP Attn Epoch  {ep+1:02d}/{epochs} | Time: {ep_time:.2f}s | Train Loss: {avg_loss:.4f}")

    # Plot Comparison
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), bp_losses, 'o-', label="Standard BP Transformer", color="#1f77b4", lw=2)
    plt.plot(range(1, epochs + 1), sam_losses, 's-', label="SAM Self-Attention Transformer", color="#2ca02c", lw=2)
    plt.title("Sequence Modeling: SAM Attention vs Standard Backprop")
    plt.xlabel("Epoch")
    plt.ylabel("Next-Token Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    chart_file = os.path.join(output_dir, "sam_attention_comparison.png")
    plt.savefig(chart_file, dpi=200)
    plt.close()

    print(f"\nBenchmark completed successfully!")
    print(f"Comparison plot saved: {chart_file}")

if __name__ == "__main__":
    run_attention_benchmark(epochs=10, batch_size=32, output_dir="sam_attention/results")
