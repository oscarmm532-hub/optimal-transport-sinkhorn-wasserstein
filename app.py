import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from ot_distributions import generate_2d_distributions
from sinkhorn_ot import (
    compute_displacement_interpolation,
    sinkhorn_log_domain,
    squared_euclidean_cost,
)

st.set_page_config(
    page_title="Optimal Transport: Sinkhorn-Knopp & Wasserstein",
    page_icon="🔀",
    layout="wide",
)

st.title("🔀 Optimal Transport: Sinkhorn-Knopp & Wasserstein Lab")
st.markdown(
    "From-scratch **Entropic Optimal Transport** built with **Python**, **NumPy**, **Matplotlib**,"
    " and **Streamlit** using the log-stabilized **Sinkhorn-Knopp** algorithm to compute 2D coupling"
    " matrices $P$, Wasserstein distances, barycentric displacement interpolation, and marginal convergence."
)

with st.sidebar:
  st.header("Optimal Transport Controls")
  preset = st.selectbox(
      "2D Distribution Pair",
      ["Gaussian Mixture → Bimodal", "Concentric Rings", "Shifted Clusters"],
      index=0,
  )
  n_points = st.slider("Points per Distribution (N)", 15, 60, 32, 1)
  eps = st.select_slider(
      "Entropic Regularization (ε)",
      options=[0.01, 0.02, 0.05, 0.08, 0.15, 0.30, 0.60],
      value=0.08,
  )
  interp_t = st.slider("Barycentric Interpolation (t)", 0.0, 1.0, 0.5, 0.05)
  max_iter = st.slider("Max Sinkhorn Iterations", 30, 300, 150, 10)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

X, Y, a, b = generate_2d_distributions(preset=preset, n_source=n_points, n_target=n_points, seed=int(seed))
C = squared_euclidean_cost(X, Y)
res = sinkhorn_log_domain(a, b, C, eps=eps, max_iter=max_iter, tol=1e-6)
X_interp = compute_displacement_interpolation(X, Y, res["P"], t=interp_t)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Regularized W₂ Distance", f"{res['w2_dist']:.3f}", delta=f"Cost: {res['ot_cost']:.3f}")
m2.metric("Coupling Entropy H(P)", f"{res['entropy']:.2f}")
m3.metric("Final Marginal Error", f"{res['marginal_errors'][-1]:.2e}", delta=f"{res['iters']} iters")
m4.metric("Sinkhorn Runtime", f"{res['runtime_ms']:.2f} ms")

col_flow, col_mat = st.columns([1.22, 1.0])

with col_flow:
  st.subheader("1. 2D Transport Plan & Barycentric Displacement")
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.6), dpi=120)

  P_norm = res["P"] / max(float(np.max(res["P"])), 1e-12)
  # Dibujar solo conexiones relevantes para mantener claridad visual
  threshold = 0.08
  for i in range(len(X)):
    for j in range(len(Y)):
      if P_norm[i, j] > threshold:
        ax1.plot(
            [X[i, 0], Y[j, 0]],
            [X[i, 1], Y[j, 1]],
            color="#64748b",
            alpha=float(0.12 + 0.55 * P_norm[i, j]),
            linewidth=float(0.5 + 1.8 * P_norm[i, j]),
            zorder=1,
        )

  ax1.scatter(X[:, 0], X[:, 1], s=58, color="#2563eb", edgecolor="white", linewidth=0.7, zorder=3, label="Source (μ)")
  ax1.scatter(Y[:, 0], Y[:, 1], s=58, color="#dc2626", edgecolor="white", linewidth=0.7, zorder=3, label="Target (ν)")
  ax1.scatter(
      X_interp[:, 0],
      X_interp[:, 1],
      s=40,
      color="#10b981",
      marker="D",
      alpha=0.9,
      zorder=4,
      label=f"Interpolated (t={interp_t:.2f})",
  )
  ax1.set_xlabel("x₁")
  ax1.set_ylabel("x₂")
  ax1.set_title(f"Entropic Transport Flow (ε = {eps})", fontsize=10.1, fontweight="bold")
  ax1.legend(fontsize=8.0, loc="upper left")
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.12)
  st.pyplot(fig1)
  plt.close(fig1)

with col_mat:
  st.subheader("2. Coupling Matrix P (Source × Target)")
  fig2, ax2 = plt.subplots(figsize=(5.6, 4.6), dpi=120)
  im = ax2.imshow(res["P"], cmap="magma", aspect="auto")
  fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Mass Pᵢⱼ")
  ax2.set_xlabel("Target Index j")
  ax2.set_ylabel("Source Index i")
  ax2.set_title(f"Optimal Coupling Matrix (ε = {eps})", fontsize=10.1, fontweight="bold")
  fig2.subplots_adjust(left=0.12, right=0.92, top=0.90, bottom=0.12)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Sinkhorn-Knopp Marginal Convergence")
fig3, ax3 = plt.subplots(figsize=(11.2, 2.9), dpi=120)
iters = np.arange(1, len(res["marginal_errors"]) + 1)
ax3.semilogy(iters, np.maximum(res["marginal_errors"], 1e-12), color="#2563eb", linewidth=2.2, label="||P1 - a||₁ + ||Pᵀ1 - b||₁")
ax3.axhline(1e-6, color="#10b981", linestyle="--", linewidth=1.4, label="Tolerance (1e-6)")
ax3.set_xlabel("Sinkhorn Iteration")
ax3.set_ylabel("Marginal Error (log)")
ax3.set_title("Log-Domain Sinkhorn Convergence Speed", fontsize=10.1, fontweight="bold")
ax3.legend(fontsize=8.2, loc="upper right")
ax3.grid(True, linestyle="--", alpha=0.35)
fig3.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.19)
st.pyplot(fig3)
plt.close(fig3)
