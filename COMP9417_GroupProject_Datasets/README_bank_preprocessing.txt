Bank Marketing preprocessing package

Target column
- y

Dropped column
- duration

Why duration was dropped
- duration is the call duration from the last contact and can leak information that would not be available in a true pre-contact prediction setting.

Recommended preprocessing for the project
- Categorical columns: one-hot encode
- Numeric columns: standardize
- Missing values: the dataset documentation reports no missing attribute values
- Split into train/validation/test BEFORE fitting encoders or scalers

Categorical columns (9)
job, marital, education, default, housing, loan, contact, month, poutcome

Numeric columns (6)
age, balance, day, campaign, pdays, previous

Target encoding
- Recommended: no -> 0, yes -> 1

Notes
- bank-full.csv in raw form is separated by semicolons (;)
- Keep y as the classification target and do not include it in features
