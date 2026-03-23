# train_model.py

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB
import pickle

# Load dataset
df = pd.read_csv("emails.csv")

# Columns (as per your dataset)
TEXT_COLUMN = "text"
LABEL_COLUMN = "spam"

# Handle missing values
df = df.dropna()

# Check unique values in spam column
print("Unique labels:", df[LABEL_COLUMN].unique())

# Convert labels if needed
# Case 1: if labels are "spam"/"ham"
if df[LABEL_COLUMN].dtype == object:
    df[LABEL_COLUMN] = df[LABEL_COLUMN].map({
        "spam": 1,
        "ham": 0
    })

# Features & Labels
X = df[TEXT_COLUMN]
y = df[LABEL_COLUMN]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF Vectorizer (better accuracy)
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1,2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Prediction
y_pred = model.predict(X_test_vec)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {accuracy * 100:.2f}%\n")

print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model and vectorizer saved!")