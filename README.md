# 🎓 Student Performance Prediction System

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Latest-red.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A machine learning application developed as part of the **AlgoHub Software House Machine Learning Internship**. This project predicts whether a student is likely to perform well based on historical academic and demographic information using classification algorithms.

---

# 📌 Project Overview

The Student Performance Prediction System is an end-to-end machine learning project that includes:

- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Training
- Model Evaluation
- Model Serialization
- Interactive Streamlit Web Application

The project compares **Logistic Regression** and **Random Forest Classifier**, evaluates both models using multiple classification metrics, and deploys the best-performing model through a modern Streamlit interface.

---


# 🏗️ Project Workflow

### 📊 Data Processing

- Data Cleaning
- Missing Value Handling
- Duplicate Removal
- Feature Encoding
- Feature Scaling
- Feature Engineering

### 🤖 Machine Learning

- Logistic Regression
- Random Forest Classifier
- Hyperparameter Selection
- Model Comparison

### 📈 Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report
- ROC-AUC (if applicable)

### 🌐 Deployment

- Streamlit
- Plotly Interactive Charts
- Session State
- Responsive UI

---

# 📂 Project Structure

```text
StudentPerformancePrediction/
│
├── data/
│   ├── cleaned_student_data.csv
│   ├── final_training_data.csv
│   ├── Student_Performance.csv
│   └── engineered_student_data.csv
│
├── images/
│
├── models/
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── target_encoder.pkl
│   └── metrics.json
│
├── reports/
│   ├── eda_report.md
│
├── src/
│   ├── config.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# 🛠️ Installation

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/omaimasiddiqui/AlgoHub_Task2_StudentPerformancePrediction.git
cd AlgoHub_Task2_StudentPerformancePrediction
```

---

## 2️⃣ Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open automatically in your default web browser.

---

# 💻 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Matplotlib
- Seaborn

---

# 📊 Model Comparison

| Model | Purpose |
|--------|---------|
| Logistic Regression | Baseline classification model |
| Random Forest Classifier | Ensemble model for improved accuracy |

The best-performing model is automatically selected based on evaluation metrics.

---

# ✨ Features

- 📊 Exploratory Data Analysis
- 🧹 Data Cleaning
- ⚙️ Feature Engineering
- 🤖 Multiple Machine Learning Models
- 📈 Model Evaluation Dashboard
- 🌐 Interactive Streamlit Application
- 📥 Download Prediction Results
- 📊 Interactive Plotly Visualizations
- 💾 Serialized ML Models
- 📱 Responsive User Interface

---


# 📄 License

This project is licensed under the **MIT License**.