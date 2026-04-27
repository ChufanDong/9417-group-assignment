"""
Bonus: residual-weighted AGOP experiment.

What this script does:
1) train a smooth predictor on synthetic tabular data,
2) compute standard AGOP and residual-weighted AGOP split directions,
3) find at least one disagreement case,
4) compare split quality on test RMSE.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42


@dataclass
class DirectionResult:
    seed: int
    alignment_abs_cos: float
    rmse_standard: float
    rmse_residual_weighted: float
    improved: bool


def make_dataset(seed: int, n_samples: int = 2400, d: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, d))

    # Two local mechanisms: first half mainly depends on x0, second half on x1/x2.
    regime = (X[:, 0] > 0).astype(float)
    y_a = 2.5 * np.sin(1.8 * X[:, 0]) + 0.6 * X[:, 3]
    y_b = 2.2 * (X[:, 1] ** 2) - 1.8 * X[:, 2] + 0.4 * X[:, 4]
    noise = rng.normal(scale=0.35 + 0.25 * np.abs(X[:, 1]), size=n_samples)
    y = (1.0 - regime) * y_a + regime * y_b + noise
    return X, y


def fit_predictor(X_train: np.ndarray, y_train: np.ndarray) -> KernelRidge:
    # Smooth model: finite-difference gradients are stable.
    model = KernelRidge(alpha=0.35, kernel="rbf", gamma=0.7)
    model.fit(X_train, y_train)
    return model


def finite_diff_gradients(
    model: KernelRidge, X: np.ndarray, eps: float = 1e-3
) -> np.ndarray:
    n, d = X.shape
    grads = np.zeros((n, d), dtype=float)
    for j in range(d):
        step = np.zeros(d, dtype=float)
        step[j] = eps
        preds_plus = model.predict(X + step)
        preds_minus = model.predict(X - step)
        grads[:, j] = (preds_plus - preds_minus) / (2.0 * eps)
    return grads


def agop_from_grads(grads: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if weights is None:
        return (grads.T @ grads) / grads.shape[0]
    w = np.asarray(weights, dtype=float).reshape(-1)
    w = np.maximum(w, 0.0)
    w_sum = w.sum()
    if w_sum <= 1e-12:
        return (grads.T @ grads) / grads.shape[0]
    weighted = grads * np.sqrt(w[:, None])
    return (weighted.T @ weighted) / w_sum


def top_eigenvector(M: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(M)
    v = vecs[:, np.argmax(vals)]
    return v / (np.linalg.norm(v) + 1e-12)


def alignment_abs_cos(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.abs(np.dot(v1, v2) / ((np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-12)))


def split_eval_rmse(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, direction: np.ndarray
) -> float:
    proj_train = X_train @ direction
    thr = float(np.median(proj_train))
    mask_left = proj_train <= thr
    mask_right = ~mask_left

    # Safety: fallback if one side is too small.
    if mask_left.sum() < 8 or mask_right.sum() < 8:
        model = Ridge(alpha=1.0).fit(X_train, y_train)
        pred = model.predict(X_test)
        return float(np.sqrt(mean_squared_error(y_test, pred)))

    left_model = Ridge(alpha=1.0).fit(X_train[mask_left], y_train[mask_left])
    right_model = Ridge(alpha=1.0).fit(X_train[mask_right], y_train[mask_right])

    proj_test = X_test @ direction
    test_left = proj_test <= thr
    pred = np.empty_like(y_test, dtype=float)
    pred[test_left] = left_model.predict(X_test[test_left])
    pred[~test_left] = right_model.predict(X_test[~test_left])

    return float(np.sqrt(mean_squared_error(y_test, pred)))


def run_one_seed(seed: int) -> DirectionResult:
    X, y = make_dataset(seed=seed)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_SEED
    )
    X_train, _X_val, y_train, _y_val = train_test_split(
        X_temp, y_temp, test_size=(0.15 / 0.85), random_state=RANDOM_SEED
    )

    model = fit_predictor(X_train, y_train)
    grads = finite_diff_gradients(model, X_train)
    residuals = y_train - model.predict(X_train)

    A_std = agop_from_grads(grads)
    A_res = agop_from_grads(grads, weights=residuals**2)
    v_std = top_eigenvector(A_std)
    v_res = top_eigenvector(A_res)

    rmse_std = split_eval_rmse(X_train, y_train, X_test, y_test, v_std)
    rmse_res = split_eval_rmse(X_train, y_train, X_test, y_test, v_res)
    align = alignment_abs_cos(v_std, v_res)

    return DirectionResult(
        seed=seed,
        alignment_abs_cos=align,
        rmse_standard=rmse_std,
        rmse_residual_weighted=rmse_res,
        improved=bool(rmse_res < rmse_std),
    )


def main() -> None:
    np.random.seed(RANDOM_SEED)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "bonus_residual_weighted_agop_results.csv"

    # Try multiple seeds and keep evidence for disagreement + improvement.
    records: list[dict[str, float | int | bool]] = []
    for seed in range(40, 90):
        r = run_one_seed(seed)
        records.append(
            {
                "seed": r.seed,
                "alignment_abs_cos": r.alignment_abs_cos,
                "rmse_standard": r.rmse_standard,
                "rmse_residual_weighted": r.rmse_residual_weighted,
                "rmse_delta_std_minus_res": r.rmse_standard - r.rmse_residual_weighted,
                "disagree_direction": bool(r.alignment_abs_cos < 0.95),
                "improved": r.improved,
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)

    has_disagreement = bool(df["disagree_direction"].any())
    has_improvement = bool(df["improved"].any())

    # Simple test traces for reproducibility checks.
    print("[TEST] result rows:", len(df))
    print("[TEST] disagreement found:", has_disagreement)
    print("[TEST] improvement found:", has_improvement)

    assert has_disagreement, "No disagreement case found. Try adjusting dataset construction."
    assert has_improvement, "No improvement case found. Try adjusting model/data settings."

    best = df.sort_values("rmse_delta_std_minus_res", ascending=False).iloc[0]
    print("\nBest improvement case:")
    print(best.to_string())
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
