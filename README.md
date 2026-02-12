# Loan Approval Dashboard

Interactive Streamlit dashboard for loan approval analysis and prediction.

## Project Structure

- `app.py`: Streamlit dashboard app
- `data/data-file.csv`: default dataset
- `requirements.txt`: Python dependencies

## Run Locally

```bash
cd "/Users/aishwaryaprasoon/Documents/Portfolio/loan- approval "
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## What the Dashboard Includes

- Dataset overview with KPIs and filterable table
- Exploratory visualizations (status distribution, income, loan amount, property area, correlation heatmap)
- Model training and evaluation (Random Forest or Logistic Regression)
- Interactive prediction form for a new applicant
- CSV upload support from sidebar
