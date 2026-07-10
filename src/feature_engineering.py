import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler
from config import PROCESSED_DATA_PATH, ENGINEERED_DATA_PATH, SCALER_PATH

def engineer_features_and_scale(input_path: str, output_path: str) -> None:
    print("\nFeature Engineering & Scaling...")
    df = pd.read_csv(input_path)

    # --- 1. Feature Engineering ---
    core_subjects = ['math_score', 'science_score', 'english_score']
    if all(col in df.columns for col in core_subjects):
        print("   [+] Engineering new feature: 'score_variance'")
        # A low variance means consistent scores; high variance means they excel in some and fail in others
        df['score_variance'] = df[core_subjects].std(axis=1)
    
    if 'overall_score' in df.columns and 'study_hours' in df.columns:
        print("   [+] Engineering new feature: 'study_efficiency'")
        # Add 0.1 to study_hours to avoid DivisionByZero errors for students who study 0 hours
        df['study_efficiency'] = df['overall_score'] / (df['study_hours'] + 0.1)

    # --- 2. Feature Scaling ---
    target_col = 'final_grade'
    numerical_cols = [col for col in df.columns if df[col].dtype in ['int64', 'float64'] and df[col].nunique() > 10]
    
    if target_col in numerical_cols:
        numerical_cols.remove(target_col)

    print(f"   [+] Scaling continuous features: {numerical_cols}")
    
    scaler = StandardScaler()
    # Fit and transform the numerical columns
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    joblib.dump(scaler, SCALER_PATH)
    print(f"   [+] Saved StandardScaler to {SCALER_PATH}")

    # --- 3. Save Final Dataset ---
    df.to_csv(output_path, index=False)
    print(f"Success! Engineered dataset saved to: {output_path}")
    print(f"Final Engineered Shape: {df.shape}")

if __name__ == "__main__":
    engineer_features_and_scale(PROCESSED_DATA_PATH, ENGINEERED_DATA_PATH)