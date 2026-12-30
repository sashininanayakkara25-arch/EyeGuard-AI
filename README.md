EyeGuard AI 👁️

Real-Time Eye Activity & Blink Rate Monitoring System

EyeGuard AI is an AI-based application designed to monitor eye activity in real time using a webcam.

Features

- Real-time eye detection
- AI-based OPEN and CLOSED eye classification
- Automatic blink counting
- Blink rate calculation
- Eye activity status monitoring
- Experimental fatigue risk indicator
- Live Streamlit dashboard
- Monitoring data export as CSV

Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Scikit-learn
- Streamlit
- HOG Feature Extraction
- Linear Support Vector Classifier (LinearSVC)

AI Implementation

EyeGuard AI uses Histogram of Oriented Gradients (HOG) to extract eye image features and a LinearSVC machine learning model to classify eye states as OPEN or CLOSED.

The system processes webcam frames and calculates blink activity in real time.

Model Evaluation

- Accuracy: 96.34%
- Precision: 95.24%
- Recall: 97.56%
- F1 Score: 96.39%

Evaluation was conducted using a held-out test set of 82 images.

How to Run

1. Install dependencies: "pip install -r requirements.txt"
2. Run webcam application: "python webcam_ai.py"
3. Run dashboard: "streamlit run dashboard.py"

Project Purpose

This project demonstrates how artificial intelligence and computer vision can be used to monitor eye activity and blink patterns.

Note: This is an educational prototype, not a medically validated diagnostic system.

Developer

Individual AI Final Project – EyeGuard A
