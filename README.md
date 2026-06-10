# Amazon Product Review Sentiment Analysis

## Overview
NLP pipeline to classify Amazon product reviews as
Positive, Negative, or Neutral using TF-IDF + SVM.

## Dataset
- Amazon Fine Food Reviews (50,000 reviews)
- Source: Kaggle

## Tech Stack
- Python, Pandas, NLTK, Scikit-learn, Matplotlib, Seaborn

## Results
| Model | Accuracy |
|-------|----------|
| Logistic Regression | 85.37% |
| SVM (LinearSVC) | 85.37% |

## How to Run
pip install -r requirements.txt
python sentiment_analysis.py