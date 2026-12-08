# SAM-KAN: Training Kolmogorov-Arnold Networks via Synaptic Alignment

This repository introduces **SAM-KAN**, integrating Kolmogorov-Arnold Networks (KAN) with the **Synaptic Alignment Method (SAM / NeuroSGD)** biologically plausible credit assignment framework (PNAS 2026).

---

## Key Questions Answered

### 1. Could we train a KAN using SAM? Would it simplify?
**Yes.** Standard KAN parameterizes each edge as a non-linear 1D basis function $\phi(x) = w_b b(x) + \sum_k c_k B_k(x)$.
Under standard Backpropagation (BP), passing error signals backwards requires computing the exact transposed Jacobian:
$$\delta^{(l-1)} = \mathbf{J}^T \delta^{(l)} = \left[ \frac{\partial \phi_{ij}}{\partial x_i} \right]^T \delta^{(l)}$$
Evaluating the recursive Cox-de Boor derivatives $B_k'(x)$ for every edge on every backward step is the primary computational and memory bottleneck of KANs.

With **Synaptic Alignment (SAM)**:
- **Forward:** Each layer computes non-linear basis expansions $\Phi(x)$ followed by forward linear projection $W$.
- **Backward:** Error signals $\delta$ are projected backward across layers via the learned synaptic feedback pathways ($W_{\text{fb}}$) and modulated by learned synaptic alignment matrices $V$.
- **Weight Updates:** The update to forward weights is:
  $$\Delta W \propto (\delta \cdot V)^T \Phi(x)$$
  which only requires the cached forward basis activations $\Phi(x)$. **No basis derivatives $\frac{d\Phi}{dx}$ are ever computed!**

---

### 2. What parts of a KAN are used to make backprop stable or doable?
1. **The Base / Residual Branch ($w_b \cdot \text{SiLU}(x)$):**
   - *Purpose in BP:* B-spline basis functions have strictly compact, local support. If activations land outside the knot interval or where basis functions are flat, gradients vanish. The smooth, global $\text{SiLU}$ branch acts as a **gradient highway** so error signals can flow through deep layers.
2. **Cox-de Boor Derivative Evaluation Graph:**
   - *Purpose in BP:* Evaluating $\frac{d}{dx} B_k(x)$ across all knots to compute layer Jacobians.
3. **Dynamic Grid Extension & Knot Re-anchoring:**
   - *Purpose in BP:* As weights update, activation distributions drift. Without periodic grid updates to re-anchor knots, activations escape the spline domain, causing gradient starvation or saturation.
4. **Learnable Scale Normalization (`scale_base`, `scale_sp`, LayerNorm):**
   - *Purpose in BP:* Keeps inputs from exploding outside $[-1, 1]$.

---

### 3. Can we use SAM and remove those parts?

| Component | Standard KAN (Backprop) | Streamlined SAM-KAN | Can it be removed? |
| :--- | :--- | :--- | :--- |
| **Spline Derivative Kernels ($B_k'(x)$)** | Required for $\mathbf{J}^T \delta$ | **Bypassed completely.** Error is propagated via learned feedback projection. | **Yes, 100% eliminated.** |
| **Residual Base Branch ($\text{SiLU}$)** | Essential gradient highway to prevent dead zones | Backward credit assignment no longer depends on $\phi'(x)$ | **Yes, eliminated.** |
| **Dynamic Knot Grid Re-anchoring** | Required so gradients don't vanish | Gradients do not vanish via $\phi'$. Paired with orthogonal Chebyshev polynomials + LayerNorm, knot grids are unneeded. | **Yes, eliminated.** |
| **Input Normalization (LayerNorm)** | Prevents input divergence | Keeps activations in $[-1, 1]$ where polynomial bases are bounded. | **Keep** (standard, cheap). |

---

## Architectures in this Folder

1. **`StandardKANNet` (`models.py`)**:
   - Baseline KAN with cubic B-splines ($G=5, k=3$) + $\text{SiLU}$ base branch.
   - Trained via standard PyTorch autograd backpropagation through the B-splines.

2. **`SAMKANNet` (`models.py`)**:
   - Streamlined architecture enabled by SAM:
     - Replaces B-spline knot grids with orthogonal Chebyshev polynomials $T_k(x)$.
     - Uses `LayerNorm` instead of complex dynamic grid re-anchoring.
     - Eliminates the $\text{SiLU}$ residual base branch.
     - Dual-network feedback alignment: learned $V$ alignment matrices modulate backward credit assignment.
     - Trained via Synaptic Alignment (zero basis derivatives).

---

## Multi-Task Benchmark

We evaluate both architectures across two distinct tasks:
1. **Task 1: Fashion-MNIST Image Classification** (Complex non-linear texture & 10 classes).
2. **Task 2: Continuous Non-Linear Function Regression / Decomposition** (Canonical scientific KAN benchmark):
   $$f(x_1, x_2, x_3, x_4) = \sin(\pi x_1) \cdot \cos(\pi x_2) + \exp(x_3 \cdot x_4) + x_1^2 - x_2^2$$

### Running the Benchmark

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 /home/medlar/Projects/.venv/bin/python sam_kan/train_compare.py \
  --output_dir sam_kan/results
```
