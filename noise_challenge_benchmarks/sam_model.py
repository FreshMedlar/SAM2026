import torch
import torch.nn as nn
import torch.nn.functional as F

class SAMLinear(nn.Module):
    """
    Linear layer equipped with SAM (Synaptic Alignment / NeuroSGD) dual pathways:
    - W: forward weight matrix (maps in_dim -> out_dim)
    - V: learned synaptic modulation matrix
    """
    def __init__(self, in_features, out_features, is_first=False, is_last=False, seed=42):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.is_first = is_first
        self.is_last = is_last
        
        self.w = nn.Linear(in_features, out_features, bias=False)
        # V matrix modulates the backward synaptic transmission
        if not is_last:
            self.v = nn.Linear(out_features, out_features, bias=False)
            nn.init.eye_(self.v.weight)
        else:
            self.v = None
            
        self.ha = None
        self.hb = None
        self.hb_grad = None

    def forward(self, x):
        self.ha = x
        self.hb = self.w(x)
        return self.hb

    def backproj(self, y):
        """Projects error signal backward across this layer's W."""
        self.hb_grad = y
        # In SAM backward: sha_transpose = W^T @ y^T
        sha = torch.mm(y, self.w.weight)
        return sha

class SAMNet(nn.Module):
    """
    Synaptic Alignment Model (SAM / NeuroSGD) architecture:
    [in_features] -> [hidden] -> [hidden] -> [hidden] -> [out_features]
    """
    def __init__(self, in_features=784, hidden=200, out_features=10, is_backward=False):
        super().__init__()
        layer_sizes = [in_features, hidden, hidden, hidden, out_features]
        self.layers = nn.ModuleList()
        
        for i in range(len(layer_sizes) - 1):
            is_first = (i == 0)
            is_last = (i == len(layer_sizes) - 2)
            self.layers.append(
                SAMLinear(layer_sizes[i], layer_sizes[i+1], is_first=is_first, is_last=is_last)
            )
        self.is_backward = is_backward

    def forward(self, x):
        h = x.view(x.shape[0], -1)
        for i, layer in enumerate(self.layers):
            z = layer(h)
            if not layer.is_last and not self.is_backward:
                h = F.relu(z)
            else:
                h = z
        return h

    def backproj(self, y):
        """Passes the feedback error backward through each layer."""
        cur = y
        for layer in reversed(self.layers):
            cur = layer.backproj(cur)
        return cur


def update_sam_gradients(net_forward, net_feedback, lr_w=1.0, lr_v=1.0, lr_w_prime=0.2, lr_v_prime=4.0):
    """
    Core SAM / SAL gradient update rules from run_netv_compare_with_bp.py:
    Updates W (forward), V (synaptic alignment), and feedback weights.
    """
    for t, s in zip(net_forward.layers, net_feedback.layers):
        tha = t.ha             # Forward input [N, in_dim]
        thb = t.hb             # Forward pre-activation [N, out_dim]
        shb = s.hb_grad        # Feedback error [N, out_dim]
        shbtha = shb.T.mm(tha) # [out_dim, in_dim]

        # 1. Update forward W
        if s.is_last:
            twgrad = shb.T.mm(tha)
        else:
            # V-modulation of error signal: gthb = shb @ s.v.weight
            gthb = shb.mm(s.v.weight)
            # ReLU activation derivative mask
            mask = (thb > 0).float()
            twgrad = (gthb * mask).T.mm(tha)

        t.w.weight.grad = twgrad * lr_w

        # 2. Update alignment matrix V
        if not s.is_last:
            tha_next = F.relu(thb)
            svgrad = shb.T.mm(tha_next) * lr_v_prime
            s.v.weight.grad = svgrad

        # 3. Update feedback layer weights
        if not t.is_first and t.v is not None and not s.is_last:
            swgrad = shbtha.mm(t.v.weight.T) * lr_w_prime
            tvgrad = s.w.weight.T.mm(shbtha) * lr_v
            s.w.weight.grad = swgrad
            t.v.weight.grad = tvgrad
