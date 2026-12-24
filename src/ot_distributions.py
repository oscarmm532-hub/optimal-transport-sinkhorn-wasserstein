import numpy as np


def generate_2d_distributions(
    preset: str = "Gaussian Mixture → Bimodal",
    n_source: int = 35,
    n_target: int = 35,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Genera pares de distribuciones discretas 2D (X, Y) con pesos uniformes (a, b)."""
  rng = np.random.default_rng(seed)

  if preset == "Gaussian Mixture → Bimodal":
    X = rng.normal(loc=[-1.6, 0.0], scale=[0.45, 0.65], size=(n_source, 2))
    n1 = n_target // 2
    n2 = n_target - n1
    Y1 = rng.normal(loc=[1.6, 1.3], scale=[0.40, 0.35], size=(n1, 2))
    Y2 = rng.normal(loc=[1.7, -1.2], scale=[0.40, 0.35], size=(n2, 2))
    Y = np.vstack([Y1, Y2])

  elif preset == "Concentric Rings":
    theta_x = rng.uniform(0.0, 2.0 * np.pi, size=n_source)
    r_x = 0.75 + rng.normal(0.0, 0.07, size=n_source)
    X = np.column_stack([r_x * np.cos(theta_x), r_x * np.sin(theta_x)])

    theta_y = rng.uniform(0.0, 2.0 * np.pi, size=n_target)
    r_y = 2.05 + rng.normal(0.0, 0.10, size=n_target)
    Y = np.column_stack([r_y * np.cos(theta_y), r_y * np.sin(theta_y)])

  else:  # "Shifted Clusters"
    X1 = rng.normal(loc=[-1.5, -1.0], scale=0.35, size=(n_source // 2, 2))
    X2 = rng.normal(loc=[-1.2, 1.2], scale=0.35, size=(n_source - n_source // 2, 2))
    X = np.vstack([X1, X2])

    Y1 = rng.normal(loc=[1.5, -1.1], scale=0.35, size=(n_target // 2, 2))
    Y2 = rng.normal(loc=[1.4, 1.1], scale=0.35, size=(n_target - n_target // 2, 2))
    Y = np.vstack([Y1, Y2])

  a = np.full(n_source, 1.0 / n_source, dtype=float)
  b = np.full(n_target, 1.0 / n_target, dtype=float)
  return X, Y, a, b
