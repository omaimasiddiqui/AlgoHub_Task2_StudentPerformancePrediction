import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from config import IMAGES_DIR

def get_metrics(y_true, y_pred, y_prob=None):
    """Calculates classification metrics."""
    # We use average='weighted' because of our slight class imbalance
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "Recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    # ROC-AUC requires One-vs-Rest (ovr) for multi-class targets
    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob, multi_class='ovr')
    return metrics

def plot_confusion_matrix(y_true, y_pred, model_name):
    """Generates and saves a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual Grade')
    plt.xlabel('Predicted Grade')
    plt.savefig(os.path.join(IMAGES_DIR, f'cm_{model_name.replace(" ", "_")}.png'), bbox_inches='tight')
    plt.close()

def plot_feature_importance(model, feature_names, model_name):
    """Generates and saves a feature importance bar chart."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        df = df.sort_values(by='Importance', ascending=False).head(10)

        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=df, palette='viridis')
        plt.title(f'Top 10 Feature Importances - {model_name}')
        plt.savefig(os.path.join(IMAGES_DIR, f'feature_importance_{model_name.replace(" ", "_")}.png'), bbox_inches='tight')
        plt.close()