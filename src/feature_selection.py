import pandas as pd
import os
from config import ENGINEERED_DATA_PATH, SELECTED_DATA_PATH

def select_features(input_path: str, output_path: str) -> None:
    print("\nFeature Selection...")
    df = pd.read_csv(input_path)
    initial_features = len(df.columns)
    features_to_drop = ['math_score', 'science_score', 'english_score']
    columns_to_drop = [col for col in features_to_drop if col in df.columns]
    
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
        print(f"   [-] Dropped highly correlated features: {columns_to_drop}")
    else:
        print("   [i] No redundant features found to drop.")

    # Save the final dataset
    df.to_csv(output_path, index=False)
    final_features = len(df.columns)
    
    print(f"Success! Final dataset ready for training saved to: {output_path}")
    print(f"Feature Count reduced from {initial_features} to {final_features}")

if __name__ == "__main__":
    select_features(ENGINEERED_DATA_PATH, SELECTED_DATA_PATH)