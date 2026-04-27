Churn preprocessing package

Target column
- Exited

Dropped columns
- RowNumber
- CustomerId
- Surname

Recommended preprocessing for the project
- Categorical columns: impute with most_frequent, then one-hot encode.
- Numeric columns: median imputation, then standardize.
- Split into train/validation/test BEFORE fitting imputers or scalers.
- Convert target Exited to binary integer if needed (it is already 0/1 in this file).

Categorical columns (2)
Geography, Gender

Numeric columns (8)
CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary

Notes
- This is a cleaned intermediate file, not the final encoded/scaled modeling matrix.
- Keep Exited as the classification target and do not include it in features.
