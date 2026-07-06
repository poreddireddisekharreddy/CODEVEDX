import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ==========================================
# Create Charts Folder
# ==========================================

os.makedirs("charts", exist_ok=True)

# ==========================================
# Load Dataset
# ==========================================

try:
    df = pd.read_csv("student_data.csv")

except FileNotFoundError:
    print("student_data.csv not found!")
    exit()

# ==========================================
# Dataset Preview
# ==========================================

print("\n===== DATASET PREVIEW =====")
print(df.head())

# ==========================================
# Missing Values
# ==========================================

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Fill Missing Values

df.fillna(df.mean(numeric_only=True), inplace=True)

# ==========================================
# Dataset Information
# ==========================================

print("\n===== DATASET INFO =====")
print(df.info())

# ==========================================
# Statistical Summary
# ==========================================

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# ==========================================
# Chart 1
# Attendance vs Final Marks
# ==========================================

plt.figure(figsize=(8,5))

plt.scatter(
    df["Attendance"],
    df["FinalMarks"]
)

plt.xlabel("Attendance (%)")
plt.ylabel("Final Marks")
plt.title("Attendance vs Final Marks")

plt.savefig(
    "charts/attendance_vs_marks.png"
)

plt.close()

# ==========================================
# Chart 2
# Study Hours vs Final Marks
# ==========================================

plt.figure(figsize=(8,5))

plt.scatter(
    df["StudyHours"],
    df["FinalMarks"]
)

plt.xlabel("Study Hours")
plt.ylabel("Final Marks")
plt.title("Study Hours vs Final Marks")

plt.savefig(
    "charts/studyhours_vs_marks.png"
)

plt.close()

# ==========================================
# Chart 3
# Assignment Score vs Final Marks
# ==========================================

plt.figure(figsize=(8,5))

plt.scatter(
    df["AssignmentScore"],
    df["FinalMarks"]
)

plt.xlabel("Assignment Score")
plt.ylabel("Final Marks")
plt.title("Assignment Score vs Final Marks")

plt.savefig(
    "charts/assignment_vs_marks.png"
)

plt.close()

# ==========================================
# Feature Selection
# ==========================================

X = df[
    [
        "Attendance",
        "StudyHours",
        "AssignmentScore"
    ]
]

y = df["FinalMarks"]

# ==========================================
# Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Model Creation
# ==========================================

model = LinearRegression()

# ==========================================
# Model Training
# ==========================================

model.fit(
    X_train,
    y_train
)

print("\nModel Trained Successfully!")

# ==========================================
# Prediction on Test Data
# ==========================================

predictions = model.predict(
    X_test
)

# ==========================================
# Accuracy
# ==========================================

accuracy = r2_score(
    y_test,
    predictions
)

accuracy_percent = round(
    accuracy * 100,
    2
)

print(
    "\nModel Accuracy:",
    accuracy_percent,
    "%"
)

# ==========================================
# Accuracy Chart
# ==========================================

plt.figure(figsize=(6,5))

plt.bar(
    ["Accuracy"],
    [accuracy_percent]
)

plt.ylim(0,100)

plt.title(
    "Model Accuracy"
)

plt.ylabel("Percentage")

plt.savefig(
    "charts/model_accuracy.png"
)

plt.close()

# ==========================================
# Predict New Student
# ==========================================

print("\n===== STUDENT PERFORMANCE PREDICTION =====")

attendance = float(
    input("Enter Attendance (%): ")
)

study_hours = float(
    input("Enter Study Hours: ")
)

assignment_score = float(
    input("Enter Assignment Score: ")
)

new_student = [
    [
        attendance,
        study_hours,
        assignment_score
    ]
]

result = model.predict(
    new_student
)

print(
    "\nPredicted Final Marks:",
    round(result[0], 2)
)

# ==========================================
# Chart Information
# ==========================================

print("\n===== GENERATED CHARTS =====")

print("charts/attendance_vs_marks.png")
print("charts/studyhours_vs_marks.png")
print("charts/assignment_vs_marks.png")
print("charts/model_accuracy.png")