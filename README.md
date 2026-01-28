# Spam Email Classifier

A beginner-friendly machine learning project that classifies emails as spam or ham (non-spam) using a Naïve Bayes classifier.

## Project Overview

This project demonstrates basic Natural Language Processing (NLP) and machine learning concepts by building a spam email classifier. The model learns from labeled email data and can predict whether new emails are spam or not.

## Features

- **Text Preprocessing**: Removes stop words and punctuation
- **Machine Learning Model**: Uses Multinomial Naïve Bayes algorithm
- **Model Evaluation**: Provides accuracy and detailed classification metrics
- **Interactive Testing**: Test the model with your own email text
- **Model Persistence**: Save and load trained models

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/spam-email-classifier.git
cd spam-email-classifier
```
2. Install required pacakages: 
```bash 
pip install -r requirements.txt
```

3. (Optional) Download NLTK stopwords:
```bash 
python -c "import nltk; nltk.download('stopwords')"
```

4. run the main script:
```bash 
python spam_classifier.py
``` 

