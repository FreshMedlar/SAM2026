import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class BSplineBasis(nn.Module):
    """
    Vectorized B-Spline basis evaluation using Cox-de Boor recursion.
    Used by Standard KAN baseline.
    Maps input x [B, D] -> bases [B, D, G + k]
    """
    def __init__(self, in_features, grid_range=(-1.0, 1.0), num_grids=5, spline_order=3):
        super().__init__()
        self.in_features = in_features
        self.grid_range = grid_range
        self.num_grids = num_grids
        self.spline_order = spline_order
        self.num_bases = num_grids + spline_order

        h = (grid_range[1] - grid_range[0]) / num_grids
        grid = torch.linspace(
            grid_range[0] - spline_order * h,
            grid_range[1] + spline_order * h,
            num_grids + 2 * spline_order + 1,
            dtype=torch.float32
        )
        self.register_buffer("grid", grid.view(1, 1, -1))

    def forward(self, x):
        x = x.clamp(self.grid_range[0] + 1e-4, self.grid_range[1] - 1e-4).unsqueeze(-1)
        grid = self.grid

        bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).to(x.dtype)
        k = self.spline_order
        for p in range(1, k + 1):
            left_num = x - grid[:, :, :-(p + 1)]
            left_den = grid[:, :, p:-1] - grid[:, :, :-(p + 1)]
            right_num = grid[:, :, p + 1:] - x
            right_den = grid[:, :, p + 1:] - grid[:, :, 1:-p]

            bases = (left_num / (left_den + 1e-8)) * bases[:, :, :-1] + \
                    (right_num / (right_den + 1e-8)) * bases[:, :, 1:]
        return bases  # [B, D, num_bases]


class StandardKANLayer(nn.Module):
    """
    Standard Kolmogorov-Arnold Network Layer (Liu et al. / efficient-kan).
    phi(x) = w_b * silu(x) + w_s * spline(x)
    Trained with standard backpropagation (autograd through B-splines).
    """
    def __init__(self, in_features, out_features, num_grids=5, spline_order=3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_bases = num_grids + spline_order

        self.basis = BSplineBasis(in_features, num_grids=num_grids, spline_order=spline_order)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features * self.num_bases))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.02)

    def forward(self, x):
        base_out = F.silu(x).mm(self.base_weight.t())
        bases = self.basis(x)
        bases_flat = bases.view(x.size(0), -1)
        spline_out = bases_flat.mm(self.spline_weight.t())
        return base_out + spline_out


class StandardKANNet(nn.Module):
    """
    Standard Multi-Layer KAN baseline trained via standard Backpropagation.
    """
    def __init__(self, layers_hidden=[784, 64, 10], num_grids=5, spline_order=3):
        super().__init__()
        self.layers = nn.ModuleList([
            StandardKANLayer(layers_hidden[i], layers_hidden[i + 1], num_grids=num_grids, spline_order=spline_order)
            for i in range(len(layers_hidden) - 1)
        ])

    def forward(self, x):
        h = x.view(x.size(0), -1)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = F.silu(h)
        return h


# =========================================================================
# Streamlined SAM-KAN: Synaptic Alignment Kolmogorov-Arnold Network
# =========================================================================

class ChebyshevBasis(nn.Module):
    """
    Orthogonal Chebyshev polynomial basis: T_0(x)=1, T_1(x)=x, T_n(x)=2x*T_{n-1}(x) - T_{n-2}(x).
    Eliminates knot grids and periodic re-anchoring entirely.
    """
    def __init__(self, in_features, degree=8):
        super().__init__()
        self.in_features = in_features
        self.degree = degree

    def forward(self, x):
        x_clamped = torch.tanh(x)
        bases = [torch.ones_like(x_clamped), x_clamped]
        for n in range(2, self.degree + 1):
            bases.append(2.0 * x_clamped * bases[-1] - bases[-2])
        return torch.stack(bases, dim=-1)  # [B, D, degree + 1]


class SAMKANLayer(nn.Module):
    """
    Streamlined Forward SAM-KAN Layer:
    - Orthogonal Chebyshev polynomial basis + parameter-free LayerNorm
    - Matches exact parameter count of Standard KAN (degree=8 yields 9 basis functions per input)
    - Forward weights W: maps [phi_dim -> out_features]
    """
    def __init__(self, in_features, out_features, degree=8, is_first=False, is_last=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree
        self.is_first = is_first
        self.is_last = is_last

        # Parameter-free normalization so parameter count matches Standard KAN exactly
        self.norm = nn.LayerNorm(in_features, elementwise_affine=False)
        self.basis = ChebyshevBasis(in_features, degree=degree)
        self.phi_dim = in_features * (degree + 1)

        self.w = nn.Linear(self.phi_dim, out_features, bias=False)
        nn.init.normal_(self.w.weight, mean=0.0, std=0.02)

        self.x_in = None
        self.ha = None
        self.hb = None

    def forward(self, x):
        self.x_in = x.detach()
        with torch.no_grad():
            x_norm = self.norm(x)
            phi = self.basis(x_norm).view(x.size(0), -1)

        self.ha = phi.detach()
        self.hb = self.w(self.ha)
        return self.hb


class SAMFeedbackLayer(nn.Module):
    """
    Backward Feedback Layer for SAM-KAN:
    - W: Backward projection matrix [in_features -> out_features]
    - V: Learnable Synaptic Alignment matrix [out_features -> out_features]
    """
    def __init__(self, in_features, out_features, is_first=False, is_last=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.is_first = is_first
        self.is_last = is_last

        self.w = nn.Linear(in_features, out_features, bias=False)
        nn.init.normal_(self.w.weight, mean=0.0, std=0.02)

        if not is_last:
            self.v = nn.Linear(out_features, out_features, bias=False)
            nn.init.eye_(self.v.weight)
        else:
            self.v = None

        self.hb_grad = None

    def backproj(self, delta):
        self.hb_grad = delta
        sha = torch.mm(delta, self.w.weight)
        return sha


class SAMKANNet(nn.Module):
    """
    Dual-network Streamlined SAM-KAN Architecture:
    - Forward network with Chebyshev polynomial basis + LayerNorm
    - Feedback network with learned Synaptic Alignment (V matrices)
    - Zero spline autograd derivatives required!
    """
    def __init__(self, layers_hidden=[784, 64, 10], degree=8):
        super().__init__()
        self.layers_hidden = layers_hidden
        self.forward_layers = nn.ModuleList()
        self.feedback_layers = nn.ModuleList()

        num_layers = len(layers_hidden) - 1
        for i in range(num_layers):
            is_first = (i == 0)
            is_last = (i == num_layers - 1)
            in_d = layers_hidden[i]
            out_d = layers_hidden[i + 1]

            self.forward_layers.append(
                SAMKANLayer(in_d, out_d, degree=degree, is_first=is_first, is_last=is_last)
            )
            self.feedback_layers.append(
                SAMFeedbackLayer(in_d, out_d, is_first=is_first, is_last=is_last)
            )

    def forward(self, x):
        h = x.view(x.size(0), -1)
        for i, layer in enumerate(self.forward_layers):
            z = layer(h)
            if not layer.is_last:
                h = F.silu(z)
            else:
                h = z
        return h

    def backproj(self, top_error):
        cur = top_error
        for layer in reversed(self.feedback_layers):
            cur = layer.backproj(cur)
        return cur


# =========================================================================
# Synaptic Alignment Gradient Update Rule for KAN
# =========================================================================

def update_sam_kan_gradients(net, lr_w=1.0, lr_v=1.0, lr_w_prime=0.2, lr_v_prime=4.0):
    """
    Synaptic Alignment update rule across forward KAN and backward feedback layers:
    1. Forward KAN weights:
       dW = (g * mask)^T @ Phi(x)
       where g = delta @ V (for hidden layers) or delta (for last layer)
    2. Alignment matrix V:
       dV = delta^T @ post_activation
    3. Backward projection matrix W_fb:
       dW_fb = delta^T @ x_in
    """
    for t, s in zip(net.forward_layers, net.feedback_layers):
        tha = t.ha             # Forward input Phi(x) [N, phi_dim]
        thb = t.hb             # Forward pre-activation [N, out_dim]
        shb = s.hb_grad        # Feedback error delta [N, out_dim]
        x_in = t.x_in          # Forward raw input x [N, in_dim]
        N = tha.size(0)

        # 1. Forward Weight Update (dW)
        if s.is_last:
            twgrad = shb.T.mm(tha) / N
        else:
            gthb = shb.mm(s.v.weight)
            sig = torch.sigmoid(thb)
            silu_grad = sig * (1.0 + thb * (1.0 - sig))
            twgrad = (gthb * silu_grad).T.mm(tha) / N

        t.w.weight.grad = twgrad * lr_w

        # 2. Alignment Matrix Update (dV)
        if not s.is_last:
            tha_next = F.silu(thb)
            svgrad = (shb.T.mm(tha_next) / N) * lr_v_prime
            s.v.weight.grad = svgrad

        # 3. Feedback Projection Update (dW_fb)
        if not s.is_last:
            swgrad = (shb.T.mm(x_in) / N) * lr_w_prime
            s.w.weight.grad = swgrad
