# Employee Salary Prediction Dashboard

An interactive Streamlit dashboard for exploring the bundled employee salary data, comparing the regression models in the original notebook, inspecting held-out predictions, and estimating base salary for a new employee profile.

## Run locally

From this project directory, install the dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard expects `Employee_Salaries.csv` and `linear_regression_model.joblib` beside `app.py`.

## Dashboard sections

- **Overview:** dataset totals, salary summary statistics, distribution, and department comparison.
- **Data analysis:** filter by available department, division, gender, and grade values; inspect salary distributions, group comparisons, numeric correlations, and matching records.
- **Model performance:** R², mean absolute error, and train/test scores for Linear, Ridge, and Lasso Regression.
- **Actual vs predicted:** interactive held-out predictions, reference line, and error distribution.
- **Salary prediction:** a form that uses the saved Linear Regression model and the notebook's feature encoding and scaling.

## Model and data handling

The app mirrors the original notebook: it fills missing Grade values with the mode, removes duplicate rows, predicts `Base_Salary`, excludes `Department_Name`, uses an 80/20 split with `random_state=42`, applies first-level dropped one-hot encoding, and fits `StandardScaler` only on the training features. Linear Regression is loaded from the supplied joblib file. Ridge and Lasso are fitted once per Streamlit resource cache using the notebook's estimator settings (`alpha=1.0`) so their metrics and prediction plots are actual results on the same split. The Lasso iteration cap is raised to 10,000 to ensure convergence on the standardized data.

The joblib file stores only the Linear Regression estimator, not its scaler or encoded column schema. The dashboard reconstructs those objects deterministically from the bundled CSV and original split. Keep the dataset and saved model paired with the training version used for the artifact. The original notebook also fits `StandardScaler` to the encoded training split before applying the learned transform to the test split; this dashboard preserves that behavior for compatibility.

## Dependencies

Dependencies are listed in `requirements.txt`: Streamlit, pandas, NumPy, Plotly, scikit-learn, and joblib.
