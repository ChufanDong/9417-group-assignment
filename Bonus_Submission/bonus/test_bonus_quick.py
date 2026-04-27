from residual_weighted_agop_bonus import make_dataset, run_one_seed


def main() -> None:
    X, y = make_dataset(seed=42)
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] >= 2
    print("[PASS] dataset shape check")

    r = run_one_seed(52)
    assert 0.0 <= r.alignment_abs_cos <= 1.0
    assert r.rmse_standard > 0
    assert r.rmse_residual_weighted > 0
    print("[PASS] one-seed pipeline check")
    print(
        f"[TRACE] seed={r.seed}, align={r.alignment_abs_cos:.4f}, "
        f"rmse_std={r.rmse_standard:.4f}, rmse_res={r.rmse_residual_weighted:.4f}"
    )


if __name__ == "__main__":
    main()
