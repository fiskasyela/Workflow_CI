import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import dagshub

dagshub.init(repo_owner='diaryempish', repo_name='proyek-sistem-machine-learning', mlflow=True)

def main():
    try:
        df = pd.read_csv('../preprocessing/diabetes_preprocessing/diabetes_processed.csv')
    except FileNotFoundError:
        print("Data not found. Please run automate_fiska_syela_aisylw35.py first.")
        return
        
    X = df.drop(columns=['target'])
    y = df['target']
    
    param_grid = {
        'n_estimators': [10, 50],
        'max_depth': [None, 5]
    }
    grid = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3)
    
    with mlflow.start_run():
        grid.fit(X, y)
        best_model = grid.best_estimator_
        
        preds = best_model.predict(X)
        r2 = r2_score(y, preds)
        mse = mean_squared_error(y, preds)
        
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("r2_score", r2)
        mlflow.log_metric("mse", mse)
        
        plt.figure(figsize=(6,5))
        plt.scatter(y, preds, alpha=0.5)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title('Actual vs Predicted')
        plt.savefig('actual_vs_predicted.png')
        mlflow.log_artifact('actual_vs_predicted.png')
        plt.close()
        
        plt.figure(figsize=(6,5))
        sns.barplot(x=best_model.feature_importances_, y=X.columns)
        plt.title('Feature Importances')
        plt.savefig('feature_importances.png')
        mlflow.log_artifact('feature_importances.png')
        plt.close()
        
        mlflow.sklearn.log_model(best_model, "model")

if __name__ == "__main__":
    main()
