 # ============================================
# Amazon Product Review Sentiment Analysis
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# ============================================
# 1. LOAD DATA
# ============================================
print("Loading data...")
df = pd.read_csv('data/Reviews.csv')

# Use 50,000 reviews (faster training)
df = df.head(50000)

print(f"Dataset shape: {df.shape}")
print(df['Score'].value_counts())

# ============================================
# 2. CREATE SENTIMENT LABELS
# ============================================
# Score 1-2 = Negative, 3 = Neutral, 4-5 = Positive
def get_sentiment(score):
    if score <= 2:
        return 'Negative'
    elif score == 3:
        return 'Neutral'
    else:
        return 'Positive'

df['Sentiment'] = df['Score'].apply(get_sentiment)
print("\nSentiment Distribution:")
print(df['Sentiment'].value_counts())

# ============================================
# 3. TEXT PREPROCESSING
# ============================================
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    # Lowercase
    text = str(text).lower()
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize
    tokens = text.split()
    # Remove stopwords + lemmatize
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words]
    return ' '.join(tokens)

print("\nCleaning text... (takes 1-2 mins)")
df['Cleaned_Review'] = df['Text'].apply(clean_text)
print("Cleaning done!")

# ============================================
# 4. TRAIN/TEST SPLIT
# ============================================
X = df['Cleaned_Review']
y = df['Sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {len(X_train)}")
print(f"Test size:  {len(X_test)}")

# ============================================
# 5. TF-IDF VECTORIZATION
# ============================================
print("\nApplying TF-IDF...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ============================================
# 6. MODEL TRAINING
# ============================================

# --- Model 1: Logistic Regression ---
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_tfidf, y_train)
lr_pred = lr_model.predict(X_test_tfidf)
lr_acc  = accuracy_score(y_test, lr_pred)
print(f"Logistic Regression Accuracy: {lr_acc:.4f}")

# --- Model 2: SVM (LinearSVC) ---
print("\nTraining SVM (LinearSVC)...")
svm_model = LinearSVC(random_state=42, max_iter=2000)
svm_model.fit(X_train_tfidf, y_train)
svm_pred = svm_model.predict(X_test_tfidf)
svm_acc  = accuracy_score(y_test, svm_pred)
print(f"SVM Accuracy: {svm_acc:.4f}")

# ============================================
# 7. RESULTS & VISUALIZATION
# ============================================
print("\n--- Best Model Report ---")
print(classification_report(y_test, svm_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, svm_pred,
                      labels=['Positive','Neutral','Negative'])
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Positive','Neutral','Negative'],
            yticklabels=['Positive','Neutral','Negative'])
plt.title('Confusion Matrix — SVM Model')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("Graph saved as confusion_matrix.png")

# Sentiment Distribution Plot
plt.figure(figsize=(7, 5))
df['Sentiment'].value_counts().plot(kind='bar', color=['green','gray','red'])
plt.title('Sentiment Distribution in Dataset')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('sentiment_distribution.png')
plt.show()

# ============================================
# 8. TEST WITH YOUR OWN REVIEW
# ============================================
def predict_sentiment(review_text):
    cleaned = clean_text(review_text)
    vectorized = tfidf.transform([cleaned])
    prediction = svm_model.predict(vectorized)
    return prediction[0]

print("\n--- Test Your Own Review ---")
test_reviews = [
    "This product is absolutely amazing! Best purchase ever.",
    "Terrible quality, completely waste of money.",
    "It's okay, nothing special about it."
]

for review in test_reviews:
    sentiment = predict_sentiment(review)
    print(f"Review: {review[:50]}...")
    print(f"Predicted Sentiment: {sentiment}\n")
