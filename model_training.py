import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import nltk
from nltk.corpus import stopwords
import re

# Download stopwords
nltk.download('stopwords')

def clean_text(text):
    """Clean and preprocess text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
    return text

def create_sample_data():
    """Create sample training data"""
    data = {
        'text': [
            'I love this product! It is amazing and works perfectly.',
            'This is the worst thing I have ever bought.',
            'It is okay, nothing special but does the job.',
            'Absolutely fantastic! Would recommend to everyone.',
            'Terrible quality, very disappointed with purchase.',
            'Good value for money, satisfied with my order.',
            'Poor customer service and bad experience.',
            'Excellent product, fast delivery, great packaging!',
            'Not what I expected, quite disappointed.',
            'Amazing quality, will buy again for sure!',
            'Mediocre product, average performance.',
            'Outstanding service and top-notch quality.',
            'Waste of money, completely useless.',
            'Pretty good, meets expectations.',
            'Horrible experience, never buying again.',
            'Love it! Better than expected.',
            'So-so product, could be better.',
            'Brilliant! Exceeded all my expectations.',
            'Very poor quality, broke after one use.',
            'Perfect in every way, highly recommended!'
        ],
        'sentiment': [
            'positive', 'negative', 'neutral', 'positive', 'negative',
            'positive', 'negative', 'positive', 'negative', 'positive',
            'neutral', 'positive', 'negative', 'positive', 'negative',
            'positive', 'neutral', 'positive', 'negative', 'positive'
        ]
    }
    return pd.DataFrame(data)

def train_model():
    """Train the sentiment analysis model"""
    print("Creating training data...")
    df = create_sample_data()
    
    print("Cleaning text data...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=1000)
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['sentiment']
    
    print("Training model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy:.2f}")
    
    # Save model and vectorizer
    joblib.dump(model, 'sentiment_model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    print("Model saved successfully!")
    
    return model, vectorizer, accuracy

if __name__ == "__main__":
    train_model()