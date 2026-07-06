import os
import re
import pickle

import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.linear_model import (
    LogisticRegression
)

from sklearn.metrics import (
    accuracy_score
)

# ==========================================
# Create Charts Folder
# ==========================================

os.makedirs(
    "charts",
    exist_ok=True
)

# ==========================================
# Load Dataset
# ==========================================

try:

    df = pd.read_csv(
        "news.csv"
    )

except FileNotFoundError:

    print(
        "news.csv not found!"
    )

    exit()

# ==========================================
# Dataset Preview
# ==========================================

print("\n===== DATASET =====")

print(df.head())

# ==========================================
# Chart 1
# Label Distribution
# ==========================================

plt.figure(figsize=(6,5))

df["label"].value_counts().plot(
    kind="bar"
)

plt.title(
    "Real vs Fake News"
)

plt.xlabel("Label")
plt.ylabel("Count")

plt.savefig(
    "charts/label_distribution.png"
)

plt.close()

# ==========================================
# Text Cleaning
# ==========================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r'[^a-zA-Z ]',
        '',
        text
    )

    return text

df["text"] = df["text"].apply(
    clean_text
)

# ==========================================
# Chart 2
# Top Frequent Words
# ==========================================

all_words = " ".join(
    df["text"]
)

words = all_words.split()

word_counts = Counter(
    words
)

top_words = word_counts.most_common(
    10
)

word_names = [
    x[0]
    for x in top_words
]

word_values = [
    x[1]
    for x in top_words
]

plt.figure(figsize=(10,5))

plt.bar(
    word_names,
    word_values
)

plt.xticks(rotation=45)

plt.title(
    "Top Frequent Words"
)

plt.savefig(
    "charts/top_words.png"
)

plt.close()

# ==========================================
# Features and Labels
# ==========================================

X = df["text"]

y = df["label"]

# ==========================================
# TF-IDF
# ==========================================

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(
    X
)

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
# Model
# ==========================================

model = LogisticRegression()

# ==========================================
# Train
# ==========================================

model.fit(
    X_train,
    y_train
)

print(
    "\nModel Trained Successfully!"
)

# ==========================================
# Evaluate
# ==========================================

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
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
# Chart 3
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

plt.savefig(
    "charts/model_accuracy.png"
)

plt.close()

# ==========================================
# Save Model
# ==========================================

pickle.dump(
    model,
    open(
        "model.pkl",
        "wb"
    )
)

pickle.dump(
    vectorizer,
    open(
        "vectorizer.pkl",
        "wb"
    )
)

print(
    "\nModel Saved Successfully!"
)

# ==========================================
# Prediction Function
# ==========================================

def predict_news(news):

    news = clean_text(
        news
    )

    news_vector = vectorizer.transform(
        [news]
    )

    prediction = model.predict(
        news_vector
    )[0]

    probability = model.predict_proba(
        news_vector
    )

    confidence = round(
        max(probability[0]) * 100,
        2
    )

    return prediction, confidence

# ==========================================
# User Prediction
# ==========================================

print(
    "\n===== FAKE NEWS DETECTION ====="
)

user_news = input(
    "Enter News Text:\n"
)

prediction, confidence = predict_news(
    user_news
)

print(
    "\nPrediction:",
    prediction
)

print(
    "Confidence:",
    confidence,
    "%"
)

# ==========================================
# Generated Charts
# ==========================================

print(
    "\nGenerated Charts:"
)

print(
    "charts/label_distribution.png"
)

print(
    "charts/top_words.png"
)

print(
    "charts/model_accuracy.png"
)