# Electrical Grid Stability Predictor (Team GridCore, Project #63)

Streamlit web app for our Introduction to Machine Learning final project (Yerkin Sherniyaz and Sabyrkhanov Aldair). It predicts whether a simulated four-node electrical grid is stable or unstable using our tuned RBF SVM model from Week 3.

## Files
- `Dataset63.csv`: Electrical Grid Stability Simulated Data (10,000 rows).
- `train_model.py`: Runs our Week 2 and Week 3 preprocessing, trains the StandardScaler + RBF SVM pipeline, prints test accuracy and macro F1, and saves `model.joblib`.
- `model.joblib`: Saved trained pipeline loaded by the web app.
- `app.py`: Streamlit application.
- `.streamlit/config.toml`: Light theme settings.
- `requirements.txt`: Python dependencies with `scikit-learn` pinned to the exact training version.

## How to run locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train and save the model (optional if `model.joblib` is already present):
   ```bash
   python train_model.py
   ```

3. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```
