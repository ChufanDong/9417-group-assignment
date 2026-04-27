# Bonus: Residual-weighted AGOP

This folder contains a compact implementation for the project bonus section.

## What is implemented

1. **Conceptual justification**  
   Residual weighting focuses AGOP on samples that are still poorly explained by the current predictor, so the split direction can prioritize underfit regions.

2. **Implementation**  
   We compute:
   - standard AGOP: `mean(grad f(x_i) grad f(x_i)^T)`
   - residual-weighted AGOP: weighted version using `w_i = (y_i - f(x_i))^2`

3. **Disagreement example**  
   The script scans multiple random seeds and records seeds where top eigenvectors from the two AGOP matrices differ (`|cos(theta)| < 0.95`).

4. **Performance comparison**  
   For each direction, we build a one-split model (median-threshold split + ridge model per leaf) and compare test RMSE.

## Files

- `residual_weighted_agop_bonus.py`: main experiment script
- `test_bonus_quick.py`: quick sanity checks
- `outputs/bonus_residual_weighted_agop_results.csv`: generated results table

## Run

```bash
python bonus/residual_weighted_agop_bonus.py
python bonus/test_bonus_quick.py
```

## Note for report

- In your title page, add `+bonus` as requested.
- Quote one seed with disagreement + improvement from the generated CSV and explain why residual weighting helps in that case.
