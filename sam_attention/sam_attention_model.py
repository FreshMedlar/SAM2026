import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SAMLinear(nn.Module):
    """
    Linear projection with learned backward synaptic alignment matrix V.
    """
    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.w = nn.Linear(in_features, out_features, bias=bias)
        self.v = nn.Linear(out_features, out_features, bias=bias)
        nn.init.eye_(self.v.weight)
        
        self.cached_input = None
        self.cached_output = None

    def forward(self, x):
        self.cached_input = x
        out = self.w(x)
        self.cached_output = out
        return out

    def update_gradients(self, delta, lr_w=1.0, lr_v_prime=0.1):
        """
        delta: incoming error signal of shape [..., out_features]
        Modulates error via V and computes weight updates via outer product.
        Returns: projected error signal for preceding layer [..., in_features]
        """
        # Clip local error signal to prevent runaway growth
        d_norm = torch.norm(delta)
        if d_norm > 5.0:
            delta = delta * (5.0 / d_norm)

        # 1. Modulate error with V: g = delta @ V
        g = self.v(delta)
        
        # Flatten batch and sequence dimensions for outer product
        in_flat = self.cached_input.reshape(-1, self.cached_input.shape[-1])
        g_flat = g.reshape(-1, g.shape[-1])
        delta_flat = delta.reshape(-1, delta.shape[-1])
        
        # Outer products: dW = g^T @ input
        self.w.weight.grad = (g_flat.T @ in_flat) * (lr_w / in_flat.shape[0])
        
        # Synaptic alignment matrix update: dV = delta^T @ output
        out_flat = self.cached_output.reshape(-1, self.cached_output.shape[-1])
        self.v.weight.grad = (delta_flat.T @ out_flat) * (lr_v_prime / out_flat.shape[0])
        
        # Backproject error to layer input
        dx = torch.matmul(g, self.w.weight)
        return dx


class SAMCausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention block using SAM synaptic backward modulation.
    """
    def __init__(self, d_model=128, n_heads=4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Projections equipped with SAM V-matrices
        self.q_proj = SAMLinear(d_model, d_model)
        self.k_proj = SAMLinear(d_model, d_model)
        self.v_proj = SAMLinear(d_model, d_model)
        self.out_proj = SAMLinear(d_model, d_model)

        # Cached tensors for SAM credit assignment
        self.cached_q = None
        self.cached_k = None
        self.cached_v = None
        self.cached_attn_weights = None

    def forward(self, x):
        B, T, C = x.shape

        # 1. Linear Projections
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2) # [B, H, T, D]
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        self.cached_q = q
        self.cached_k = k
        self.cached_v = v

        # 2. Causal Attention Scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale # [B, H, T, T]
        causal_mask = torch.tril(torch.ones(T, T, device=x.device)).bool()
        scores = scores.masked_fill(~causal_mask, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        self.cached_attn_weights = attn_weights

        # 3. Context aggregation
        context = torch.matmul(attn_weights, v) # [B, H, T, D]
        context = context.transpose(1, 2).contiguous().view(B, T, C)

        # 4. Output projection
        out = self.out_proj(context)
        return out

    def backward_sam(self, delta_out, lr_w=1.0, lr_v=2.0):
        """
        SAM feedback credit assignment across the attention core without autograd:
        1. Modulates error through out_proj using SAM V-matrix.
        2. Routes error to V via attention matrix A^T.
        3. Routes error to Q and K via score routing with attention gating mask A.
        4. Updates W_q, W_k, W_v, W_o.
        """
        B, T, C = delta_out.shape
        H, D = self.n_heads, self.head_dim

        # 1. Backproject through output projection
        d_context = self.out_proj.update_gradients(delta_out, lr_w=lr_w, lr_v_prime=lr_v)
        d_context = d_context.view(B, T, H, D).transpose(1, 2) # [B, H, T, D]

        # 2. Value gradient: dV = A^T @ d_context
        A = self.cached_attn_weights # [B, H, T, T]
        dv = torch.matmul(A.transpose(-2, -1), d_context) # [B, H, T, D]
        dv_flat = dv.transpose(1, 2).contiguous().view(B, T, C)
        dx_v = self.v_proj.update_gradients(dv_flat, lr_w=lr_w, lr_v_prime=lr_v)

        # 3. Attention score error with gating mask: dScores = (d_context @ V^T) * A * scale
        v = self.cached_v # [B, H, T, D]
        d_scores = torch.matmul(d_context, v.transpose(-2, -1)) * A * self.scale # [B, H, T, T]

        # 4. Query and Key gradients:
        # dQ = dScores @ K
        # dK = dScores^T @ Q
        k = self.cached_k
        q = self.cached_q
        dq = torch.matmul(d_scores, k).transpose(1, 2).contiguous().view(B, T, C)
        dk = torch.matmul(d_scores.transpose(-2, -1), q).transpose(1, 2).contiguous().view(B, T, C)

        dx_q = self.q_proj.update_gradients(dq, lr_w=lr_w, lr_v_prime=lr_v)
        dx_k = self.k_proj.update_gradients(dk, lr_w=lr_w, lr_v_prime=lr_v)

        # Sum projected errors from Q, K, V branches
        dx_total = dx_q + dx_k + dx_v
        return dx_total


class SAMTransformerBlock(nn.Module):
    """
    Complete Transformer block (Attention + MLP) with SAM synaptic backward rules.
    """
    def __init__(self, d_model=128, n_heads=4, d_mlp=256):
        super().__init__()
        self.attn = SAMCausalSelfAttention(d_model=d_model, n_heads=n_heads)
        self.mlp_fc = SAMLinear(d_model, d_mlp)
        self.mlp_proj = SAMLinear(d_mlp, d_model)
        
        self.cached_mlp_z = None

    def forward(self, x):
        # Attention sub-block with residual
        attn_out = self.attn(x)
        x = x + attn_out

        # MLP sub-block with residual
        z = self.mlp_fc(x)
        self.cached_mlp_z = z
        h = F.relu(z)
        mlp_out = self.mlp_proj(h)
        x = x + mlp_out
        return x

    def backward_sam(self, delta, lr_w=1.0, lr_v=0.1):
        # 1. Backprop through MLP sub-block
        d_mlp_proj = self.mlp_proj.update_gradients(delta, lr_w=lr_w, lr_v_prime=lr_v)
        # ReLU gating mask
        d_relu = d_mlp_proj * (self.cached_mlp_z > 0).float()
        d_mlp_fc = self.mlp_fc.update_gradients(d_relu, lr_w=lr_w, lr_v_prime=lr_v)
        
        # Residual branch addition (scaled)
        delta_attn = 0.5 * (delta + d_mlp_fc)

        # 2. Backprop through Attention sub-block
        d_attn = self.attn.backward_sam(delta_attn, lr_w=lr_w, lr_v=lr_v)
        
        # Residual branch addition (scaled)
        return 0.5 * (delta_attn + d_attn)
