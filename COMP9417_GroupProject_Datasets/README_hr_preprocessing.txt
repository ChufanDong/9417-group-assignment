HR Employee Attrition preprocessing package

Target column
- Attrition

Dropped columns
- EmployeeNumber
- EmployeeCount
- Over18
- StandardHours

Recommended preprocessing for the project
- Categorical columns: impute with most_frequent, then one-hot encode.
- Numeric columns: median imputation, then standardize.
- Split into train/validation/test BEFORE fitting imputers or scalers.
- Convert target Attrition from Yes/No to 1/0 during modeling.

Categorical columns (7)
BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, OverTime

Numeric columns (23)
Age, DailyRate, DistanceFromHome, Education, EnvironmentSatisfaction, HourlyRate, JobInvolvement, JobLevel, JobSatisfaction, MonthlyIncome, MonthlyRate, NumCompaniesWorked, PercentSalaryHike, PerformanceRating, RelationshipSatisfaction, StockOptionLevel, TotalWorkingYears, TrainingTimesLastYear, WorkLifeBalance, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager

Notes
- This file is a cleaned intermediate version for preprocessing and training preparation.
- It is not yet one-hot encoded, scaled, or split.
