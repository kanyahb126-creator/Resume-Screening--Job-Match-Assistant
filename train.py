
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load cleaned dataset
df = pd.read_csv("cleaned_resume.csv")

X = df["cleaned_resume"]
y = df["Category"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train model
print("\nTraining started...")
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")

print("\nMODEL RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Weighted F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/resume_classifier.pkl")

print("\nModel saved successfully!")

# Test sample resume
sample = """
Python machine learning data analysis
SQL pandas numpy deep learning
"""

prediction = model.predict([sample])

print("\nPredicted Resume Category:", prediction[0])
