import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from config import DATA_PATH, EDA_REPORT_PATH, PROCESSED_DATA_PATH, MODELS_DIR

def generate_eda_report(data_path: str, report_path: str) -> None:
    """
    Dynamically analyzes the dataset and generates a markdown EDA report.
    """
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}. Please place your CSV there.")
        return

    print("Loading dataset and analyzing structure...")
    df = pd.read_csv(data_path)
    
    # Automatically determine feature types
    num_features = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = df.select_dtypes(include=['object', 'str', 'category', 'bool']).columns.tolist()
    
    # Missing values and duplicates
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0]
    duplicates = df.duplicated().sum()

    # Target variable heuristic 
    target_keywords = ['target', 'label', 'status', 'grade', 'performance', 'pass', 'score', 'result']
    potential_targets = [col for col in df.columns if any(kw in col.lower() for kw in target_keywords)]

    # Start building the Markdown report
    report = []
    report.append("# Automated Exploratory Data Analysis (EDA) Report\n")
    
    report.append("## 1. Dataset Overview")
    report.append(f"- **Total Rows:** {df.shape[0]}")
    report.append(f"- **Total Columns:** {df.shape[1]}")
    report.append(f"- **Duplicate Rows:** {duplicates}\n")
    
    report.append("## 2. Feature Types")
    report.append(f"- **Numerical Features ({len(num_features)}):** {', '.join(num_features) if num_features else 'None'}")
    report.append(f"- **Categorical Features ({len(cat_features)}):** {', '.join(cat_features) if cat_features else 'None'}\n")
    
    report.append("## 3. Missing Values Report")
    if not missing_data.empty:
        for col, count in missing_data.items():
            report.append(f"- **{col}:** {count} missing values")
    else:
        report.append("- No missing values detected.\n")

    report.append("\n## 4. Potential Target Variable(s)")
    if potential_targets:
        report.append(f"- Automatically detected potential targets: **{', '.join(potential_targets)}**")
    else:
        report.append("- Could not automatically identify a target variable. Please specify manually.")

    report.append("\n## 5. Statistical Summary (Numerical Features)")
    report.append(df.describe().to_markdown())
    
    # Write to file
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    
    print(f"Success! EDA Report generated at: {report_path}")
    pass

def clean_and_preprocess(data_path: str, output_path: str) -> None:
    """
    Cleans dataset, removes duplicates/IDs, applies encoding, and saves the result.
    """
    print("\nData Cleaning...")
    df = pd.read_csv(data_path)
    initial_shape = df.shape

    # 1. Drop duplicates
    df = df.drop_duplicates()
    print(f"   [-] Dropped {initial_shape[0] - df.shape[0]} duplicate rows.")

    # 2. Drop useless columns (student_id)
    if 'student_id' in df.columns:
        df = df.drop(columns=['student_id'])
        print("   [-] Dropped 'student_id' column.")

    # 3. Handle Target Variable (Label Encoding)
    target_col = 'final_grade'
    if target_col in df.columns:
        print(f"   [+] Encoding target variable: '{target_col}'")
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])
        
        # Save the encoder so Streamlit can use it later to decode predictions
        encoder_path = os.path.join(MODELS_DIR, 'target_encoder.pkl')
        joblib.dump(le, encoder_path)
        print(f"   [+] Saved Target Encoder to {encoder_path}")

    # 4. Handle Categorical Features (One-Hot Encoding)
    cat_features = df.select_dtypes(include=['object', 'str', 'category', 'bool']).columns.tolist()
    if target_col in cat_features:
        cat_features.remove(target_col)

    if cat_features:
        print(f"   [+] One-Hot Encoding features: {cat_features}")
        df = pd.get_dummies(df, columns=cat_features, drop_first=True)
        
    # 5. Save cleaned data
    df.to_csv(output_path, index=False)
    print(f"Success! Cleaned dataset saved to: {output_path}")
    print(f"Final Dataset Shape: {df.shape}")

if __name__ == "__main__":
    # generate_eda_report(DATA_PATH, EDA_REPORT_PATH)
    clean_and_preprocess(DATA_PATH, PROCESSED_DATA_PATH)