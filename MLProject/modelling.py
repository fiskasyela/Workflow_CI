import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import mlflow

os.environ['MLFLOW_TRACKING_URI'] = "http://localhost:8080"

def main():
    try:
        df = pd.read_csv('../preprocessing/diabetes_preprocessing/diabetes_processed.csv')
    except FileNotFoundError:
        print("Data not found. Please run automate_fiska_syela_aisylw35.py first.")
        return
        
    X = df.drop(columns=['target'])
    y = df['target']
    
    mlflow.sklearn.autolog()
    
    with mlflow.start_run():
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X, y)

if __name__ == "__main__":
    main()
