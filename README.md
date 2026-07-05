# Diabetes-Disease-Prediction-Model
# 🩺 Diabetes Prediction System using Machine Learning

A modern Machine Learning web application built with **Python** and **Streamlit** that predicts whether a person is likely to have diabetes based on medical parameters. The application compares multiple machine learning algorithms, visualizes data insights, and generates downloadable reports in CSV and PDF formats.

---

## 📌 Project Overview

Diabetes is one of the most common chronic diseases worldwide. Early prediction can help patients receive timely medical care.

This project uses the **Pima Indians Diabetes Dataset** and applies multiple Machine Learning algorithms to predict diabetes risk based on user inputs such as glucose level, BMI, blood pressure, insulin, age, and other medical features.

The application also provides:

- Interactive user interface
- Data visualization
- Model comparison
- Prediction confidence
- PDF & CSV report generation

---

# 🚀 Features

✅ User-friendly Streamlit interface

✅ Predict diabetes using Machine Learning

✅ Compare multiple ML models

- Support Vector Machine (SVM)
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest

✅ Displays

- Prediction Result
- Prediction Confidence
- Diabetes Probability
- BMI Category
- User Input Summary

✅ Dataset Analysis

- Summary Statistics
- Correlation Heatmap
- Outcome Distribution
- Feature Distribution

✅ Model Evaluation

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

✅ Download Reports

- CSV Report
- PDF Report

---

# 🛠 Technologies Used

| Technology | Purpose |
|------------|----------|
| Python | Programming Language |
| Streamlit | Web Application |
| Pandas | Data Handling |
| NumPy | Numerical Computation |
| Matplotlib | Visualization |
| Seaborn | Data Visualization |
| Scikit-Learn | Machine Learning |
| ReportLab | PDF Generation |
| Pillow | Image Processing |

---

# 📂 Dataset

Dataset Used:

**Pima Indians Diabetes Dataset**

Features:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

Target:

- Outcome
    - 0 → No Diabetes
    - 1 → Diabetes

---

# 🤖 Machine Learning Models Used

## 1. Support Vector Machine (SVM)

Used as the primary prediction model.

---

## 2. Logistic Regression

Used for comparison with SVM.

---

## 3. K-Nearest Neighbors (KNN)

Distance-based classification algorithm.

---

## 4. Random Forest

Ensemble learning algorithm using multiple decision trees.

---

# 📊 Model Evaluation Metrics

The application compares all models using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

# 📈 Data Visualizations

The application includes:

- Correlation Heatmap
- Outcome Distribution
- Feature Distribution
- Model Comparison Chart
- Confusion Matrices

---

# 📥 Generated Reports

Users can download:

### CSV Report

Contains:

- Dataset Statistics
- Model Accuracy
- Precision
- Recall
- F1 Score

### PDF Report

Contains:

- Model Comparison
- Dataset Summary
- Performance Metrics

---

# 📷 Application Screens

Add screenshots here after uploading them.

Example:

```
screenshots/
│── home.png
│── prediction.png
│── visualization.png
│── reports.png
```

---

# ⚙ Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/Diabetes-Prediction-System.git
```

---

## Move into Project Folder

```bash
cd Diabetes-Prediction-System
```

---

## Install Required Packages

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
streamlit run app.py
```

---

# 📁 Project Structure

```
Diabetes-Prediction-System/
│
├── app.py
├── diabetes.csv
├── img.jpeg
├── README.md
```

---

# 📊 Workflow

```
Load Dataset
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Scaling
      │
      ▼
Train-Test Split
      │
      ▼
Train ML Models
      │
      ▼
Compare Models
      │
      ▼
Take User Input
      │
      ▼
Predict Diabetes
      │
      ▼
Display Results
      │
      ▼
Generate Reports
```

---

# 🎯 Future Improvements

- Deep Learning Model
- XGBoost Implementation
- Patient Login System
- Database Integration
- Doctor Dashboard
- Cloud Deployment
- Mobile Responsive UI
- Explainable AI (SHAP/LIME)

---

# 📚 Libraries Used

```text
numpy
pandas
streamlit
scikit-learn
matplotlib
seaborn
reportlab
pillow
```

---

# 💻 Requirements

Python 3.10+

Recommended IDE:

- VS Code

---

# 👨‍💻 Author

**Rajat Kumar Nayak**

AI & Machine Learning Enthusiast

Currently learning:

- Python
- Machine Learning
- Deep Learning
- AI/ML Projects



# ⭐ If you like this project

Please give this repository a ⭐ on GitHub.

It motivates me to build more AI & Machine Learning projects.