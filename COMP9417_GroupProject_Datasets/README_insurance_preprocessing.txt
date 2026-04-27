Medical Insurance preprocessing package

Target column
- annual_medical_cost

Dropped columns
- person_id, annual_premium, monthly_premium, claims_count, avg_claim_amount, total_claims_paid, is_high_risk, had_major_procedure

Why these columns were dropped
- person_id: identifier only
- annual_premium / monthly_premium: premium variables that are too close to downstream cost structure
- claims_count / avg_claim_amount / total_claims_paid: directly claims-related summary fields with strong leakage risk for cost prediction
- is_high_risk / had_major_procedure: high-risk downstream flags with leakage risk

Recommended preprocessing for the project
- Categorical columns: impute with most_frequent, then one-hot encode.
- Numeric columns: median imputation, then standardize.
- Split into train/validation/test BEFORE fitting imputers or scalers.

Categorical columns (10)
sex, region, urban_rural, education, marital_status, employment_status, smoker, alcohol_freq, plan_type, network_tier

Numeric columns (35)
age, income, household_size, dependents, bmi, visits_last_year, hospitalizations_last_3yrs, days_hospitalized_last_3yrs, medication_count, systolic_bp, diastolic_bp, ldl, hba1c, deductible, copay, policy_term_years, policy_changes_last_2yrs, provider_quality, risk_score, chronic_count, hypertension, diabetes, asthma, copd, cardiovascular_disease, cancer_history, kidney_disease, liver_disease, arthritis, mental_health, proc_imaging_count, proc_surgery_count, proc_physio_count, proc_consult_count, proc_lab_count

Notes
- Keep annual_medical_cost as the regression target and do not include it in features.
- This cleaned CSV is a preprocessing-ready intermediate file, not the final fully encoded/scaled modeling matrix.
