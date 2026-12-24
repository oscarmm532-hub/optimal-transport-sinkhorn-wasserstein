# Optimal Transport: Sinkhorn-Knopp & Wasserstein Lab

A from-scratch **Entropic Optimal Transport** workstation built with **Python**, **NumPy**, **Matplotlib**, and **Streamlit** using the log-domain stabilized **Sinkhorn-Knopp** algorithm to compute 2D coupling matrices ($P$), regularized Wasserstein distances ($W_2$), barycentric displacement interpolation, and marginal convergence curves.

🚀 **Live Demo:** [Try the Sinkhorn-Knopp Optimal Transport Lab Here](https://oscar-sinkhorn-optimal-transport.streamlit.app/)

## Modular Optimal Transport Architecture
```mermaid
flowchart LR
    A["2D Discrete Distributions<br/>Source (μ, a) & Target (ν, b)"] --> B["Squared Euclidean Cost<br/>Normalized C[i, j] Matrix"]
    B --> C["Log-Domain Sinkhorn-Knopp<br/>Dual Potentials (f, g) • Regularizer ε"]
    C --> D["Optimal Coupling Matrix (P)<br/>W₂ Distance • Entropy H(P)"]
    D --> E["Geometric Diagnostics<br/>Flow Lines • Barycentric Interpolation"]
```

## Project Structure
* `src/sinkhorn_ot.py` — Implements the squared Euclidean cost matrix, log-domain stabilized **Sinkhorn-Knopp** iterations (preventing numerical underflow for small $\varepsilon$), marginal error tracking, and barycentric displacement interpolation.
* `src/ot_distributions.py` — Generates 2D discrete distribution presets (`Gaussian Mixture → Bimodal`, `Concentric Rings`, and `Shifted Clusters`) with uniform probability weights.
* `app.py` — Interactive Streamlit workstation with controls for distribution geometry, sample count ($N$), entropic regularization ($\varepsilon$), interpolation factor ($t$), and iteration budget, plotting the 2D transport flow, coupling heatmap ($P$), and marginal error convergence.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Log-Domain Numerical Stability:** Performs dual-potential updates via stabilized `logsumexp` over median-normalized cost matrices, enabling small $\varepsilon$ values without floating-point underflow.
* **Entropy–Sharpness Trade-off:** Dynamically inspects how varying $\varepsilon$ smooths the coupling matrix $P$, shifts coupling entropy $H(P)$, and alters Sinkhorn convergence speed.
* **Barycentric Displacement Interpolation:** Projects source points along the conditional expectation $\mathbb{E}_{P}[\nu \mid \mu]$ to visualize smooth geometric morphing between distributions.
<img width="935" height="398" alt="image" src="https://github.com/user-attachments/assets/6a08a819-874d-4c13-a1a0-68b25ba2c4da" />
