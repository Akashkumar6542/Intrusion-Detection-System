Intrusion Detection System Using Machine Learning

Project Overview

The Intrusion Detection System (IDS) is a machine learning-based cybersecurity application developed to analyze network traffic and identify potentially malicious activities.

The system utilizes the LightGBM (Light Gradient Boosting Machine) classification algorithm to classify network traffic based on patterns learned from a labeled dataset. It helps distinguish between normal network traffic and potentially harmful activities.

Developed using Python and Streamlit, the application provides an interactive dashboard that allows users to upload datasets, train a machine learning model, perform individual traffic inspection, and analyze multiple network traffic records through batch prediction.

The main objective of this project is to demonstrate the application of Artificial Intelligence and Machine Learning in cybersecurity for network traffic classification and intrusion detection.

Key Features

- Machine learning-based network intrusion detection.
- LightGBM classification model.
- Interactive Streamlit dashboard.
- Custom CSV dataset upload.
- Model training using labeled network traffic data.
- Individual network traffic prediction.
- Batch analysis of multiple traffic records.
- Prediction probability display.
- Model evaluation using Accuracy, Precision, Recall, and F1-Score.
- Confusion Matrix and Classification Report.
- Downloadable CSV file containing batch predictions.
- Numerical and categorical data preprocessing.

Machine Learning Algorithm

LightGBM Classifier

The system uses supervised machine learning to learn from labeled network traffic data and classify traffic into different categories.

Technologies Used

Technology| Application
Python| Core development
Streamlit| Web dashboard
LightGBM| Machine learning model
Pandas| Data processing
NumPy| Numerical operations
Scikit-learn| Preprocessing and evaluation
CSV| Dataset handling

Project Structure

Intrusion-Detection-System/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore

Installation and Execution

Clone the Repository

git clone https://github.com/Akashkumar6542/Intrusion-Detection-System.git

Navigate to the Project Directory

cd Intrusion-Detection-System

Install Dependencies

pip install -r requirements.txt

Run the Application

streamlit run app.py

The application will open at the following local URL:

http://localhost:8501

Dataset Requirements

The training dataset must be a CSV file containing network traffic features and a target column named "label".

The dataset must contain at least two distinct classes.

Example labels:

- "0"
- "1"
- "BENIGN"
- "ATTACK"

The interpretation of labels depends on the dataset used for training.

Project Objective

The objective of this project is to apply machine learning techniques to cybersecurity by analyzing network traffic patterns and identifying potential intrusions.

It demonstrates the practical implementation of machine learning, data preprocessing, model evaluation, and interactive application development.

Future Enhancements

- Real-time network traffic monitoring.
- Detection of multiple attack categories.
- Integration with live network packet analysis tools.
- Advanced visualization of attack patterns.
- Improved model optimization and feature selection.

Developer

Akash Kumar
