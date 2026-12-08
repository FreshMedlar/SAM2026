import math
import time
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from sam_attention_model import SAMTransformerBlock, SAMLinear

class SAMLanguageModel(nn.Module):
    """
    Causal Language Model built with SAM Attention and MLP blocks.
    """
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_len=128):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        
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

    def backward_sam(self, delta_logits, lr_w=1.0, lr_v=0.1):
        d_x = self.head.update_gradients(delta_logits, lr_w=lr_w, lr_v_prime=lr_v)
        for block in reversed(self.blocks):
            d_x = block.backward_sam(d_x, lr_w=lr_w, lr_v=lr_v)
        return d_x

    @torch.no_grad()
    def generate(self, prompt_idx, max_new_tokens=150, temperature=0.8):
        self.eval()
        idx = prompt_idx.clone()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_len:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        self.train()
        return idx


class StandardBPTransformer(nn.Module):
    """
    Standard PyTorch Transformer baseline trained with Autograd.
    """
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_len=128):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        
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

    @torch.no_grad()
    def generate(self, prompt_idx, max_new_tokens=150, temperature=0.8):
        self.eval()
        idx = prompt_idx.clone()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_len:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        self.train()
        return idx


def load_shakespeare(file_path="/home/medlar/Projects/screening/att_res/tinyshakespeare.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    
    encoded = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(encoded))
    train_data = encoded[:n]
    val_data = encoded[n:]
    
    return train_data, val_data, vocab_size, stoi, itos


def get_batch(data, batch_size=32, block_size=64, device="cuda"):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y


def evaluate(model, val_data, eval_iters=30, batch_size=32, block_size=64, device="cuda", vocab_size=65):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(eval_iters):
            x, y = get_batch(val_data, batch_size=batch_size, block_size=block_size, device=device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item()
    model.train()
    return total_loss / eval_iters


def run_long_comparison(steps=15000, batch_size=32, block_size=64, output_dir="results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 15,000-Step TinyShakespeare Comparison on: {device}")
    os.makedirs(output_dir, exist_ok=True)

    train_data, val_data, vocab_size, stoi, itos = load_shakespeare()
    print(f"Tokens: {len(train_data):,} train, {len(val_data):,} val | Vocab size: {vocab_size}")

    d_model = 128
    n_heads = 4
    n_layers = 2

    # =======================================================
    # 1. SAM Attention Transformer
    # =======================================================
    print("\n" + "=" * 65)
    print("1. Training SAM Self-Attention Transformer (15,000 Steps)")
    print("=" * 65)

    torch.manual_seed(42)
    sam_model = SAMLanguageModel(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=block_size).to(device)
    
    # Cosine annealing LR schedule from 0.02 down to 0.002
    opt_sam = optim.SGD(sam_model.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)
    sched_sam = optim.lr_scheduler.CosineAnnealingLR(opt_sam, T_max=steps, eta_min=0.002)

    sam_val_history = []
    t0 = time.time()

    for step in range(1, steps + 1):
        x, y = get_batch(train_data, batch_size=batch_size, block_size=block_size, device=device)
        
        opt_sam.zero_grad()
        logits = sam_model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        
        # Forward error signal
        probs = F.softmax(logits, dim=-1)
        y_oh = F.one_hot(y, vocab_size).float()
        delta_logits = (probs - y_oh) / x.shape[0]

        # SAM feedback routing
        sam_model.backward_sam(delta_logits, lr_w=1.0, lr_v=0.1)

        torch.nn.utils.clip_grad_norm_(sam_model.parameters(), 1.0)
        opt_sam.step()
        sched_sam.step()

        if step % 500 == 0 or step == steps:
            val_loss = evaluate(sam_model, val_data, eval_iters=30, batch_size=batch_size, block_size=block_size, device=device, vocab_size=vocab_size)
            sam_val_history.append((step, val_loss))
            cur_lr = sched_sam.get_last_lr()[0]
            print(f"SAM Step {step:05d}/{steps} | Train: {loss.item():.4f} | Val: {val_loss:.4f} | LR: {cur_lr:.4f} | Elapsed: {time.time()-t0:.1f}s")

    sam_total_time = time.time() - t0

    # =======================================================
    # 2. Standard Backpropagation Transformer
    # =======================================================
    print("\n" + "=" * 65)
    print("2. Training Standard BP Transformer (15,000 Steps)")
    print("=" * 65)

    torch.manual_seed(42)
    bp_model = StandardBPTransformer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=block_size).to(device)
    
    # Cosine annealing LR schedule from 1e-3 down to 1e-4
    opt_bp = optim.AdamW(bp_model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched_bp = optim.lr_scheduler.CosineAnnealingLR(opt_bp, T_max=steps, eta_min=1e-4)

    bp_val_history = []
    t0 = time.time()

    for step in range(1, steps + 1):
        x, y = get_batch(train_data, batch_size=batch_size, block_size=block_size, device=device)
        
        opt_bp.zero_grad()
        logits = bp_model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        loss.backward()

        torch.nn.utils.clip_grad_norm_(bp_model.parameters(), 1.0)
        opt_bp.step()
        sched_bp.step()

        if step % 500 == 0 or step == steps:
            val_loss = evaluate(bp_model, val_data, eval_iters=30, batch_size=batch_size, block_size=block_size, device=device, vocab_size=vocab_size)
            bp_val_history.append((step, val_loss))
            cur_lr = sched_bp.get_last_lr()[0]
            print(f"BP  Step {step:05d}/{steps} | Train: {loss.item():.4f} | Val: {val_loss:.4f} | LR: {cur_lr:.5f} | Elapsed: {time.time()-t0:.1f}s")

    bp_total_time = time.time() - t0

    # =======================================================
    # 3. Generate Sample Text from Both Models
    # =======================================================
    prompt_text = "First Citizen:\n"
    prompt_tokens = torch.tensor([[stoi[c] for c in prompt_text]], dtype=torch.long, device=device)

    print("\n" + "=" * 65)
    print("TEXT GENERATION COMPARISON (Prompt: 'First Citizen:\\n')")
    print("=" * 65)

    sam_gen_tokens = sam_model.generate(prompt_tokens, max_new_tokens=200, temperature=0.7)[0].tolist()
    sam_gen_text = "".join([itos[i] for i in sam_gen_tokens])

    bp_gen_tokens = bp_model.generate(prompt_tokens, max_new_tokens=200, temperature=0.7)[0].tolist()
    bp_gen_text = "".join([itos[i] for i in bp_gen_tokens])

    print("\n--- [SAM Attention Transformer Generation] ---")
    print(sam_gen_text)
    print("\n--- [Standard BP Transformer Generation] ---")
    print(bp_gen_text)

    # Save Results
    summary = {
        "sam_attention": {
            "final_val_loss": sam_val_history[-1][1],
            "total_time_s": sam_total_time,
            "ms_per_step": (sam_total_time / steps) * 1000.0,
            "generated_text": sam_gen_text
        },
        "standard_bp": {
            "final_val_loss": bp_val_history[-1][1],
            "total_time_s": bp_total_time,
            "ms_per_step": (bp_total_time / steps) * 1000.0,
            "generated_text": bp_gen_text
        }
    }

    with open(os.path.join(output_dir, "long_comparison_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    # Plot
    plt.figure(figsize=(10, 5))
    sam_steps, sam_vals = zip(*sam_val_history)
    bp_steps, bp_vals = zip(*bp_val_history)

    plt.plot(bp_steps, bp_vals, 'o-', label="Standard BP Transformer (Autograd)", color="#1f77b4", lw=2)
    plt.plot(sam_steps, sam_vals, 's-', label="SAM Self-Attention Transformer", color="#2ca02c", lw=2)
    plt.title("TinyShakespeare (15,000 Steps): SAM Attention vs Standard Backprop")
    plt.xlabel("Training Steps")
    plt.ylabel("Validation Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    chart_file = os.path.join(output_dir, "tinyshakespeare_15k_comparison.png")
    plt.savefig(chart_file, dpi=200)
    plt.close()

    print(f"\nBenchmark completed! Plot saved: {chart_file}")

if __name__ == "__main__":
    run_long_comparison(steps=15000, batch_size=32, block_size=64, output_dir="/home/medlar/Projects/SAM2026/sam_attention/results")
