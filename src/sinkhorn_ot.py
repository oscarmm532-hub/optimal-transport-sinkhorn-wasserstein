import time
import numpy as np


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
  """Log-sum-exp numéricamente estable."""
  m = np.max(x, axis=axis, keepdims=True)
  return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def squared_euclidean_cost(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
  """Matriz de costo cuadrática C[i, j] = ||x_i - y_j||^2."""
  x2 = np.sum(X**2, axis=1, keepdims=True)
  y2 = np.sum(Y**2, axis=1)
  return np.maximum(x2 + y2 - 2.0 * (X @ Y.T), 0.0)


def sinkhorn_log_domain(
    a: np.ndarray,
    b: np.ndarray,
    C: np.ndarray,
    eps: float = 0.08,
    max_iter: int = 120,
    tol: float = 1e-6,
) -> dict:
  """Algoritmo Sinkhorn-Knopp estabilizado en log-dominio para transporte óptimo entrópico."""
  t0 = time.perf_counter()
  a = np.asarray(a, dtype=float)
  b = np.asarray(b, dtype=float)
  a = a / np.sum(a)
  b = b / np.sum(b)

  # Escalamos C por su mediana para mantener estabilidad entre distintas geometrías
  c_scale = max(float(np.median(C)), 1e-8)
  C_norm = C / c_scale
  log_K = -C_norm / max(eps, 1e-4)

  log_a = np.log(np.maximum(a, 1e-12))
  log_b = np.log(np.maximum(b, 1e-12))

  f = np.zeros_like(a)
  g = np.zeros_like(b)
  marginal_errors = []
  cost_history = []

  for _ in range(max_iter):
    # Actualización de potenciales duales en log-dominio
    f = log_a - _logsumexp(log_K + g[None, :], axis=1)
    g = log_b - _logsumexp(log_K + f[:, None], axis=0)

    log_P = f[:, None] + log_K + g[None, :]
    P = np.exp(log_P)

    err_a = float(np.sum(np.abs(np.sum(P, axis=1) - a)))
    err_b = float(np.sum(np.abs(np.sum(P, axis=0) - b)))
    marg_err = err_a + err_b
    marginal_errors.append(marg_err)

    cost = float(np.sum(P * C))
    cost_history.append(cost)

    if marg_err < tol:
      break

  log_P = f[:, None] + log_K + g[None, :]
  P = np.exp(log_P)
  # Costo de transporte y distancia W2 regularizada (raíz del costo cuadrático)
  ot_cost = float(np.sum(P * C))
  w2_dist = float(np.sqrt(max(ot_cost, 0.0)))
  entropy = float(-np.sum(P * np.log(np.maximum(P, 1e-12))))
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  return {
      "P": P,
      "ot_cost": ot_cost,
      "w2_dist": w2_dist,
      "entropy": entropy,
      "marginal_errors": np.array(marginal_errors, dtype=float),
      "cost_history": np.array(cost_history, dtype=float),
      "iters": len(marginal_errors),
      "runtime_ms": float(elapsed_ms),
  }


def compute_displacement_interpolation(
    X: np.ndarray,
    Y: np.ndarray,
    P: np.ndarray,
    t: float = 0.5,
) -> np.ndarray:
  """Calcula la proyección baricéntrica de desplazamiento (1 - t) * X + t * T(X)."""
  row_sums = np.maximum(np.sum(P, axis=1, keepdims=True), 1e-12)
  Y_bary = (P @ Y) / row_sums
  return (1.0 - t) * X + t * Y_bary
