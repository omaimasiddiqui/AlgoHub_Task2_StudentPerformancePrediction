import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from config import ENGINEERED_DATA_PATH, IMAGES_DIR

def generate_visualizations(data_path: str, output_dir: str) -> None:
    print("\nGenerating EDA Visualizations...")
    df = pd.read_csv(data_path)

    sns.set_theme(style="whitegrid")

    # 1. Class Distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='final_grade', color='steelblue')
    plt.title('Target Variable Distribution (Class Imbalance Check)')
    plt.xlabel('Final Grade (Encoded)')
    plt.ylabel('Count')
    plt.savefig(os.path.join(output_dir, 'class_distribution.png'), bbox_inches='tight')
    plt.close()
    print("   [+] Saved class_distribution.png")

    # 2. Correlation Heatmap
    plt.figure(figsize=(12, 10))
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, cmap='coolwarm', annot=False, linewidths=0.5)
    plt.title('Feature Correlation Heatmap')
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), bbox_inches='tight')
    plt.close()
    print("   [+] Saved correlation_heatmap.png")

    # 3. Box Plots (Outlier Detection)
    plt.figure(figsize=(10, 6))
    # Selecting a few key continuous features to check for extreme outliers
    features_to_plot = ['study_hours', 'attendance_percentage', 'overall_score']
    # Ensure they exist in the dataframe before plotting
    valid_features = [f for f in features_to_plot if f in df.columns]
    
    if valid_features:
        sns.boxplot(data=df[valid_features])
        plt.title('Outlier Detection (Scaled Features)')
        plt.savefig(os.path.join(output_dir, 'box_plots.png'), bbox_inches='tight')
        plt.close()
        print("   [+] Saved box_plots.png")

    # 4. Scatter Plot (Study Efficiency vs Overall Score)
    if 'study_efficiency' in df.columns and 'overall_score' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='study_efficiency', y='overall_score', hue='final_grade', palette='viridis', alpha=0.6)
        plt.title('Study Efficiency vs Overall Score by Grade')
        plt.savefig(os.path.join(output_dir, 'scatter_plot.png'), bbox_inches='tight')
        plt.close()
        print("   [+] Saved scatter_plot.png")

    print(f"Success! All professional visualizations saved in: {output_dir}")

if __name__ == "__main__":
    generate_visualizations(ENGINEERED_DATA_PATH, IMAGES_DIR)