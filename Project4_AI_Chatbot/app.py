import os
import json
import pickle

import pandas as pd
import matplotlib.pyplot as plt

from flask import Flask
from flask import render_template
from flask import request

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# =====================================
# Create Charts Folder
# =====================================

os.makedirs("charts", exist_ok=True)

# =====================================
# Load Dataset
# =====================================

with open("intents.json", "r") as file:
    data = json.load(file)

# =====================================
# Prepare Training Data
# =====================================

texts = []
labels = []
responses = {}

for intent in data["intents"]:

    tag = intent["tag"]

    responses[tag] = intent["response"]

    for pattern in intent["patterns"]:

        texts.append(pattern)
        labels.append(tag)

# =====================================
# Generate Intent Distribution Chart
# =====================================

intent_counts = pd.Series(labels).value_counts()

plt.figure(figsize=(6, 5))

intent_counts.plot(kind="bar")

plt.title("Intent Distribution")
plt.xlabel("Intent")
plt.ylabel("Count")

plt.savefig(
    "charts/intent_distribution.png"
)

plt.close()

# =====================================
# TF-IDF Vectorization
# =====================================

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(texts)

# =====================================
# Train Model
# =====================================

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X,
    labels
)

# =====================================
# Training Accuracy
# =====================================

predictions = model.predict(X)

correct = sum(
    pred == actual
    for pred, actual in zip(predictions, labels)
)

accuracy_percent = round(
    (correct / len(labels)) * 100,
    2
)

# =====================================
# Save Model
# =====================================

pickle.dump(
    model,
    open(
        "chatbot_model.pkl",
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

# =====================================
# Terminal Information
# =====================================

print("\n==========================")
print(" AI HELPDESK CHATBOT ")
print("==========================")

print("\nIntent Classes:")

for intent in responses.keys():
    print("-", intent)

print("\nTraining Samples:", len(texts))

print(
    "Model Accuracy:",
    accuracy_percent,
    "%"
)

print(
    "\nChart Generated:"
)

print(
    "charts/intent_distribution.png"
)

# =====================================
# Chat Function
# =====================================

def get_response(message):

    vector = vectorizer.transform(
        [message]
    )

    predicted_tag = model.predict(
        vector
    )[0]

    return responses[predicted_tag]

# =====================================
# Flask App
# =====================================

app = Flask(__name__)

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    response = ""

    if request.method == "POST":

        user_message = request.form.get(
            "message"
        )

        if user_message:

            response = get_response(
                user_message
            )

    return render_template(
        "index.html",
        response=response,
        accuracy=accuracy_percent
    )

# =====================================
# Run Flask
# =====================================

if __name__ == "__main__":

    print("\nAI Helpdesk Chatbot Started")
    print("Open Browser: http://127.0.0.1:5000")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )