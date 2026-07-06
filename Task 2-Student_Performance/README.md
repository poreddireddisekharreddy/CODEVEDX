# Student Performance Prediction System

## Overview

The Student Performance Prediction System is a Machine Learning project that predicts a student's final marks based on:

* Attendance Percentage
* Study Hours
* Assignment Score

The project demonstrates the complete Machine Learning workflow including:

* Data Collection
* Data Cleaning
* Exploratory Data Analysis (EDA)
* Data Visualization
* Model Training
* Model Evaluation
* Prediction

---

## Features

* Load student dataset from CSV
* Handle missing values
* Generate statistical summaries
* Visualize relationships between features and marks
* Train a Linear Regression model
* Evaluate model accuracy using R² Score
* Predict final marks for new students

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn

---

## Dataset Features

| Feature         | Description                   |
| --------------- | ----------------------------- |
| Attendance      | Student attendance percentage |
| StudyHours      | Average study hours per day   |
| AssignmentScore | Assignment performance score  |
| FinalMarks      | Final examination marks       |

---

## Installation

pip install -r requirements.txt

---

## Run Project

python student_prediction.py

---

## Machine Learning Workflow

Dataset → Data Cleaning → EDA → Visualization → Train/Test Split → Model Training → Evaluation → Prediction

---

## Output Example

Attendance: 90

Study Hours: 7

Assignment Score: 85

Predicted Final Marks: 89.34

---

## Future Improvements

* Random Forest Regression
* GUI Interface
* Web Application using Flask
* Real-time Student Analytics Dashboard
