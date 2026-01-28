import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import pickle
import nltk
from nltk.corpus import stopwords
import string
import warnings
warnings.filterwarnings('ignore')

# Download stopwords if not already downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class SpamClassifier:
    """
    A simple spam email classifier using Naïve Bayes.
    """
    
    def __init__(self):
        self.vectorizer = CountVectorizer(stop_words='english')
        self.classifier = MultinomialNB()
        self.is_trained = False
        
    def preprocess_text(self, text):
        """
        Basic text preprocessing: remove punctuation and convert to lowercase.
        """
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        # Convert to lowercase
        text = text.lower()
        return text
    
    def train(self, emails, labels):
        """
        Train the classifier on email data.
        
        Parameters:
        emails (list): List of email texts
        labels (list): List of labels (0 for ham, 1 for spam)
        """
        # Preprocess emails
        processed_emails = [self.preprocess_text(email) for email in emails]
        
        # Convert text to numerical features
        X = self.vectorizer.fit_transform(processed_emails)
        
        # Train the classifier
        self.classifier.fit(X, labels)
        self.is_trained = True
        
        print("✅ Model training completed!")
        print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)} words")
        
    def predict(self, email_text):
        """
        Predict whether an email is spam or ham.
        
        Parameters:
        email_text (str): The email text to classify
        
        Returns:
        tuple: (prediction, confidence)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Please train first.")
        
        # Preprocess the input
        processed_text = self.preprocess_text(email_text)
        
        # Transform using the fitted vectorizer
        X = self.vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = self.classifier.predict(X)[0]
        probability = self.classifier.predict_proba(X)[0]
        
        # Get confidence
        confidence = probability[prediction]
        
        label = "spam" if prediction == 1 else "ham"
        return label, round(confidence, 3)
    
    def evaluate(self, emails, labels):
        """
        Evaluate the model on test data.
        
        Parameters:
        emails (list): List of email texts
        labels (list): List of true labels
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Please train first.")
        
        # Preprocess emails
        processed_emails = [self.preprocess_text(email) for email in emails]
        
        # Transform
        X = self.vectorizer.transform(processed_emails)
        
        # Predict
        predictions = self.classifier.predict(X)
        
        # Calculate metrics
        accuracy = accuracy_score(labels, predictions)
        
        print(f"\n📊 Model Evaluation Results:")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Total test emails: {len(labels)}")
        print("\nDetailed Report:")
        print(classification_report(labels, predictions, 
                                   target_names=['ham', 'spam']))
        
        return accuracy
    
    def save_model(self, filename='spam_classifier.pkl'):
        """
        Save the trained model to a file.
        """
        with open(filename, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'classifier': self.classifier
            }, f)
        print(f"💾 Model saved as '{filename}'")
    
    def load_model(self, filename='spam_classifier.pkl'):
        """
        Load a trained model from a file.
        """
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.classifier = data['classifier']
            self.is_trained = True
        print(f"📂 Model loaded from '{filename}'")

def create_sample_data():
    """
    Create a sample dataset if no CSV is available.
    """
    sample_data = {
        'text': [
            "Win a free iPhone! Click here to claim your prize now!",
            "Meeting scheduled for tomorrow at 3 PM in conference room B.",
            "Congratulations! You've been selected for a cash bonus!",
            "Hi John, please review the attached document when you have time.",
            "URGENT: Your account needs verification. Login immediately!",
            "Reminder: Team lunch this Friday at 12:30 PM.",
            "Get rich quick with this amazing opportunity!",
            "Project update: The deadline has been extended to next week.",
            "You've won a luxury vacation! Claim your free trip!",
            "Weekly report attached. Please provide feedback by EOD."
        ],
        'label': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = spam, 0 = ham
    }
    return pd.DataFrame(sample_data)

def main():
    """
    Main function to demonstrate the spam classifier.
    """
    print("=" * 50)
    print("📧 SPAM EMAIL CLASSIFIER - MACHINE LEARNING PROJECT")
    print("=" * 50)
    
    # Step 1: Load or create dataset
    try:
        # Try to load from CSV
        df = pd.read_csv('sample_emails.csv')
        print("📁 Loaded dataset from 'sample_emails.csv'")
    except FileNotFoundError:
        # Create sample data if CSV doesn't exist
        print("⚠️  CSV file not found. Creating sample dataset...")
        df = create_sample_data()
        df.to_csv('sample_emails.csv', index=False)
        print("📝 Created 'sample_emails.csv' with sample data")
    
    print(f"\nDataset Info:")
    print(f"Total emails: {len(df)}")
    print(f"Spam emails: {sum(df['label'])}")
    print(f"Ham emails: {len(df) - sum(df['label'])}")
    
    # Step 2: Split data
    X = df['text'].tolist()
    y = df['label'].tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"\n📊 Data Split:")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Step 3: Train classifier
    print("\n" + "=" * 30)
    print("🤖 TRAINING MODEL")
    print("=" * 30)
    
    classifier = SpamClassifier()
    classifier.train(X_train, y_train)
    
    # Step 4: Evaluate
    print("\n" + "=" * 30)
    print("🧪 MODEL EVALUATION")
    print("=" * 30)
    
    classifier.evaluate(X_test, y_test)
    
    # Step 5: Test with custom input
    print("\n" + "=" * 30)
    print("🔍 LIVE PREDICTION TEST")
    print("=" * 30)
    
    test_emails = [
        "Free gift card waiting for you! Claim now!",
        "Hi team, attached is the meeting agenda for tomorrow.",
        "You've won $1000! Click here to collect!",
        "The project deadline has been moved to next Monday."
    ]
    
    for email in test_emails:
        prediction, confidence = classifier.predict(email)
        print(f"\n📩 Email: {email[:50]}...")
        print(f"   Prediction: {prediction.upper()} (Confidence: {confidence:.1%})")
    
    # Step 6: Save model
    print("\n" + "=" * 30)
    print("💾 SAVING MODEL")
    print("=" * 30)
    
    classifier.save_model()
    
    # Step 7: Interactive mode
    print("\n" + "=" * 50)
    print("🎮 INTERACTIVE MODE")
    print("Type 'quit' to exit")
    print("=" * 50)
    
    while True:
        user_input = input("\n📧 Enter email text to classify: ").strip()
        
        if user_input.lower() == 'quit':
            print("\n👋 Exiting. Goodbye!")
            break
        
        if not user_input:
            print("⚠️  Please enter some text.")
            continue
        
        try:
            prediction, confidence = classifier.predict(user_input)
            print(f"   🎯 Result: This email is {prediction.upper()}")
            print(f"   📈 Confidence: {confidence:.1%}")
        except Exception as e:
            print(f"   ❌ Error: {e}")

if __name__ == "__main__":
    main()