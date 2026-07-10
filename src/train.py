import pandas as pd
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from config import SELECTED_DATA_PATH, BEST_MODEL_PATH, METRICS_PATH
from evaluate import get_metrics, plot_confusion_matrix, plot_feature_importance

def run_training_pipeline():
    print("\nModel Training & Evaluation...")
    df = pd.read_csv(SELECTED_DATA_PATH)

    # Separate Features (X) and Target (y)
    X = df.drop(columns=['final_grade'])
    y = df['final_grade']

    # Splitting data (80% Training, 20% Testing)
    # 'stratify=y' ensures the train/test splits have the same grade proportions
    print("   [+] Splitting data into 80% Training and 20% Testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    all_metrics = {}
    best_model_name = ""
    best_f1 = 0
    best_model_obj = None

    for name, model in models.items():
        print(f"\n   [+] Training {name}...")
        model.fit(X_train, y_train)

        # Generate Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

        # Evaluate Metrics
        print(f"   [+] Evaluating {name}...")
        metrics = get_metrics(y_test, y_pred, y_prob)
        all_metrics[name] = metrics

        # Generate Visualizations
        plot_confusion_matrix(y_test, y_pred, name)
        if name == "Random Forest":
            plot_feature_importance(model, X.columns, name)

        # Automatic Model Selection based on F1 Score
        if metrics["F1 Score"] > best_f1:
            best_f1 = metrics["F1 Score"]
            best_model_name = name
            best_model_obj = model

    # --- Phase 8: Save the Best Model ---
    print(f"\nWinner: {best_model_name} (F1 Score: {best_f1:.4f})")
    print("\nStarting Phase 8: Saving Model...")
    
    # We use joblib for serialization (saving the Python object to a file)
    joblib.dump(best_model_obj, BEST_MODEL_PATH)
    print(f"   [+] Saved {best_model_name} as a robust .pkl file to {BEST_MODEL_PATH}")

    # Save metrics to JSON for the Streamlit dashboard
    with open(METRICS_PATH, 'w') as f:
        json.dump(all_metrics, f, indent=4)
    print(f"   [+] Saved evaluation metrics to {METRICS_PATH}")

    print("\nModel Comparison:")
    comparison_df = pd.DataFrame(all_metrics).T
    print(comparison_df.to_markdown())

if __name__ == "__main__":
    run_training_pipeline()