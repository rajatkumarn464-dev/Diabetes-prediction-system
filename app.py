import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import io
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.units import inch
from datetime import datetime

# load the diabetes dataset
diabetes_df = pd.read_csv('diabetes.csv')

# group the data by outcome to get a sense of the distribution
diabetes_mean_df = diabetes_df.groupby('Outcome').mean()

# split the data into input and target variables
X = diabetes_df.drop('Outcome', axis=1)
y = diabetes_df['Outcome']

# scale the input variables using StandardScaler
scaler = StandardScaler()
scaler.fit(X)
X = scaler.transform(X)

# split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# create and train multiple models
model = svm.SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)

# Train additional models
lr_model = LogisticRegression(random_state=1, max_iter=1000)
lr_model.fit(X_train, y_train)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

rf_model = RandomForestClassifier(n_estimators=100, random_state=1)
rf_model.fit(X_train, y_train)

# make predictions on the training and testing sets
train_y_pred = model.predict(X_train)
test_y_pred = model.predict(X_test)

# calculate the accuracy of the model on the training and testing sets
train_acc = accuracy_score(train_y_pred, y_train)
test_acc = accuracy_score(test_y_pred, y_test)

# Calculate metrics for all models
models = {
    'SVM': model,
    'Logistic Regression': lr_model,
    'KNN': knn_model,
    'Random Forest': rf_model
}

model_metrics = {}
for model_name, trained_model in models.items():
    y_pred = trained_model.predict(X_test)
    model_metrics[model_name] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'predictions': y_pred
    }

# create the Streamlit app
def plot_correlation_heatmap(df):
    """Generate correlation heatmap"""
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation = df.corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, fmt='.2f', ax=ax, cbar_kws={'label': 'Correlation'})
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    return fig

def plot_outcome_distribution(df):
    """Plot outcome distribution"""
    fig, ax = plt.subplots(figsize=(8, 5))
    outcome_counts = df['Outcome'].value_counts()
    ax.bar(['No Diabetes', 'Diabetes'], outcome_counts.values, color=['#2ecc71', '#e74c3c'])
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Diabetes Outcome Distribution', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(outcome_counts.values) * 1.1)
    for i, v in enumerate(outcome_counts.values):
        ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
    return fig

def plot_feature_distributions(df):
    """Plot distributions of key features"""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    features = df.drop('Outcome', axis=1).columns
    axes = axes.ravel()
    
    for idx, feature in enumerate(features):
        axes[idx].hist(df[feature], bins=30, color='#3498db', alpha=0.7, edgecolor='black')
        axes[idx].set_title(feature, fontweight='bold')
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    return fig

def plot_confusion_matrices(model_metrics):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    for idx, (model_name, metrics) in enumerate(model_metrics.items()):
        cm = metrics['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
        axes[idx].set_title(f'{model_name} Confusion Matrix', fontweight='bold')
        axes[idx].set_ylabel('True Label')
        axes[idx].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    return fig

def plot_model_comparison(model_metrics):
    """Plot model performance comparison"""
    metrics_list = ['accuracy', 'precision', 'recall', 'f1']
    model_names = list(model_metrics.keys())
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(model_names))
    width = 0.2
    
    for i, metric in enumerate(metrics_list):
        values = [model_metrics[name][metric] for name in model_names]
        ax.bar(x + i*width, values, width, label=metric.upper())
    
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names)
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    return fig

def generate_csv_report(diabetes_df, model_metrics, bmi, dpf, preg, glucose, bp, skinthickness, insulin, age, prediction):
    """Generate CSV report"""
    report_data = {
        'Report Date': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        'Total Samples': [len(diabetes_df)],
        'Positive Cases': [sum(diabetes_df['Outcome'])],
        'Negative Cases': [len(diabetes_df) - sum(diabetes_df['Outcome'])],
    }
    
    for model_name, metrics in model_metrics.items():
        report_data[f'{model_name} Accuracy'] = [f"{metrics['accuracy']:.4f}"]
        report_data[f'{model_name} Precision'] = [f"{metrics['precision']:.4f}"]
        report_data[f'{model_name} Recall'] = [f"{metrics['recall']:.4f}"]
        report_data[f'{model_name} F1-Score'] = [f"{metrics['f1']:.4f}"]
    
    report_df = pd.DataFrame(report_data)
    
    csv_buffer = io.StringIO()
    report_df.to_csv(csv_buffer, index=False)
    
    return csv_buffer.getvalue()

def generate_pdf_report(diabetes_df, model_metrics, prediction_result, bmi_category):
    """Generate PDF report"""
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=30,
        alignment=1
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#34495e'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    story.append(Paragraph('Diabetes Prediction Model Report', title_style))
    story.append(Paragraph(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', styles['Normal']))
    story.append(Spacer(1, 0.2*inch))
    
    # Model Performance Section
    story.append(Paragraph('Model Performance Comparison', heading_style))
    
    metrics_data = [['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']]
    for model_name, metrics in model_metrics.items():
        metrics_data.append([
            model_name,
            f"{metrics['accuracy']:.4f}",
            f"{metrics['precision']:.4f}",
            f"{metrics['recall']:.4f}",
            f"{metrics['f1']:.4f}"
        ])
    
    table = Table(metrics_data, colWidths=[1.5*inch, 1*inch, 1*inch, 1*inch, 1*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(table)
    
    story.append(Spacer(1, 0.3*inch))
    
    # Dataset Statistics
    story.append(Paragraph('Dataset Statistics', heading_style))
    dataset_data = [
        ['Total Samples', str(len(diabetes_df))],
        ['Positive Cases (Diabetes)', str(sum(diabetes_df['Outcome']))],
        ['Negative Cases (No Diabetes)', str(len(diabetes_df) - sum(diabetes_df['Outcome']))]
    ]
    
    table2 = Table(dataset_data, colWidths=[3*inch, 2*inch])
    table2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(table2)
    
    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer

def app():

    img = Image.open(r"img.jpeg")
    img = img.resize((200,200))
    st.image(img,caption="Diabetes Image",width=200)


    st.title('Diabetes Prediction')

    # create the input form for the user to input new data
    st.sidebar.title('Input Features')
    preg = st.sidebar.slider('Pregnancies', 0, 17, 3)
    glucose = st.sidebar.slider('Glucose', 0, 199, 117)
    bp = st.sidebar.slider('Blood Pressure', 0, 122, 72)
    skinthickness = st.sidebar.slider('Skin Thickness', 0, 99, 23)
    insulin = st.sidebar.slider('Insulin', 0, 846, 30)
    bmi = st.sidebar.slider('BMI', 0.0, 67.1, 32.0)
    dpf = st.sidebar.slider('Diabetes Pedigree Function', 0.08, 2.42, 0.37)
    age = st.sidebar.slider('Age', 21, 81, 29)

    # make a prediction based on the user input
    input_data = [preg, glucose, bp, skinthickness, insulin, bmi, dpf, age]
    input_data_nparray = np.asarray(input_data)
    reshaped_input_data = input_data_nparray.reshape(1, -1)
    
    # Prediction button
    if st.sidebar.button('🔍 Predict', key='predict_btn'):
        prediction = model.predict(reshaped_input_data)
        prediction_proba = model.predict_proba(reshaped_input_data)
        
        # Get the confidence scores
        no_diabetes_prob = prediction_proba[0][0] * 100
        diabetes_prob = prediction_proba[0][1] * 100
        
        # BMI Category
        if bmi < 18.5:
            bmi_category = "🟢 Underweight"
        elif 18.5 <= bmi < 25:
            bmi_category = "🟢 Normal Weight"
        elif 25 <= bmi < 30:
            bmi_category = "🟡 Overweight"
        else:
            bmi_category = "🔴 Obese"
        
        # Display results
        st.write('---')
        st.subheader('📊 Prediction Results')
        
        # Create columns for better layout
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction[0] == 1:
                st.error('⚠️ **This person has diabetes.**')
            else:
                st.success('✅ **This person does not have diabetes.**')
        
        with col2:
            st.metric("Diabetes Risk", f"{diabetes_prob:.1f}%")
        
        # User Input Summary Table
        st.subheader('📋 User Input Summary')
        summary_data = {
            'Feature': ['Pregnancies', 'Glucose', 'Blood Pressure', 'Skin Thickness', 
                       'Insulin', 'BMI', 'Diabetes Pedigree Function', 'Age', 'BMI Category'],
            'Value': [preg, glucose, bp, skinthickness, insulin, f'{bmi:.1f}', 
                     f'{dpf:.4f}', age, bmi_category]
        }
        summary_df = pd.DataFrame(summary_data)
        st.table(summary_df)
        
        # Prediction Confidence
        st.subheader('🎯 Prediction Confidence')
        col3, col4 = st.columns(2)
        
        with col3:
            st.metric("No Diabetes Probability", f"{no_diabetes_prob:.1f}%")
        
        with col4:
            st.metric("Diabetes Probability", f"{diabetes_prob:.1f}%")
        
        # Confidence bar
        st.write("**Confidence Distribution:**")
        st.progress(diabetes_prob / 100)
        st.write(f"Model confidence: {max(diabetes_prob, no_diabetes_prob):.1f}%")
    else:
        st.sidebar.info('👈 Click the "Predict" button to get results')

    # display some summary statistics about the dataset
    st.header('📈 Data Analysis & Model Insights')
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(['Dataset Overview', 'Visualizations', 'Model Comparison', 'Reports'])
    
    with tab1:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric('Total Samples', len(diabetes_df))
        with col2:
            st.metric('Diabetes Cases', int(sum(diabetes_df['Outcome'])))
        with col3:
            st.metric('Healthy Cases', int(len(diabetes_df) - sum(diabetes_df['Outcome'])))
        
        st.subheader('Dataset Summary Statistics')
        st.write(diabetes_df.describe())
        
        st.subheader('Outcome Distribution')
        st.write(diabetes_mean_df)
    
    with tab2:
        st.subheader('🔥 Correlation Heatmap')
        try:
            fig_corr = plot_correlation_heatmap(diabetes_df)
            st.pyplot(fig_corr)
        except Exception as e:
            st.error(f"Error plotting correlation heatmap: {e}")
        
        st.subheader('📊 Outcome Distribution')
        try:
            fig_outcome = plot_outcome_distribution(diabetes_df)
            st.pyplot(fig_outcome)
        except Exception as e:
            st.error(f"Error plotting outcome distribution: {e}")
        
        st.subheader('📉 Feature Distributions')
        try:
            fig_dist = plot_feature_distributions(diabetes_df)
            st.pyplot(fig_dist)
        except Exception as e:
            st.error(f"Error plotting feature distributions: {e}")
    
    with tab3:
        st.subheader('🤖 Model Performance Comparison')
        
        # Model comparison metrics table
        comparison_data = []
        for model_name, metrics in model_metrics.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1']:.4f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)
        
        st.subheader('📊 Performance Comparison Chart')
        try:
            fig_compare = plot_model_comparison(model_metrics)
            st.pyplot(fig_compare)
        except Exception as e:
            st.error(f"Error plotting model comparison: {e}")
        
        st.subheader('🎯 Confusion Matrices')
        try:
            fig_cm = plot_confusion_matrices(model_metrics)
            st.pyplot(fig_cm)
        except Exception as e:
            st.error(f"Error plotting confusion matrices: {e}")
        
        # Individual model details
        st.subheader('📋 Detailed Metrics by Model')
        selected_model = st.selectbox('Select a model to view details', list(model_metrics.keys()))
        
        if selected_model:
            metrics = model_metrics[selected_model]
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric('Accuracy', f"{metrics['accuracy']:.4f}")
            with col2:
                st.metric('Precision', f"{metrics['precision']:.4f}")
            with col3:
                st.metric('Recall', f"{metrics['recall']:.4f}")
            with col4:
                st.metric('F1-Score', f"{metrics['f1']:.4f}")
    
    with tab4:
        st.subheader('📥 Download Reports')
        
        # Prepare reports
        csv_report = generate_csv_report(diabetes_df, model_metrics, bmi, dpf, preg, glucose, bp, skinthickness, insulin, age, prediction[0] if 'prediction' in locals() else None)
        pdf_report = generate_pdf_report(diabetes_df, model_metrics, None, None)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.download_button(
                label='📥 Download CSV Report',
                data=csv_report,
                file_name=f'diabetes_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                mime='text/csv'
            )
        
        with col2:
            st.download_button(
                label='📥 Download PDF Report',
                data=pdf_report.getvalue(),
                file_name=f'diabetes_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf',
                mime='application/pdf'
            )
        
        st.info('💾 Reports contain comprehensive model performance metrics and dataset statistics.')

    # display the model accuracy
    st.header('Model Accuracy')
    st.write(f'Train set accuracy: {train_acc:.2f}')
    st.write(f'Test set accuracy: {test_acc:.2f}')

if __name__ == '__main__':
    app()
