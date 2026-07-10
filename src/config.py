import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATA_PATH = os.path.join(BASE_DIR, 'data', 'Student_Performance.csv')

# Report and Image paths
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
IMAGES_DIR = os.path.join(BASE_DIR, 'images')
EDA_REPORT_PATH = os.path.join(REPORTS_DIR, 'eda_report.md')

# Ensure directories exist so we don't get errors later
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Processed Data and Models
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'cleaned_student_data.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

os.makedirs(MODELS_DIR, exist_ok=True)

# Feature Engineering Paths
ENGINEERED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'engineered_student_data.csv')
SCALER_PATH = os.path.join(MODELS_DIR, 'scaler.pkl')

# Final Selected Data Path
SELECTED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'final_training_data.csv')

# Metrics and Final Model Paths
METRICS_PATH = os.path.join(MODELS_DIR, 'metrics.json')
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'model.pkl')