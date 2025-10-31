from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import re
from nltk.corpus import stopwords
import nltk

# Download NLTK data
nltk.download('stopwords')

app = Flask(__name__)

# Load model and vectorizer
try:
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    print("Model loaded successfully!")
except:
    print("Model not found. Please run model_training.py first")
    model = None
    vectorizer = None

def clean_text(text):
    """Clean input text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
    return text

def get_sentiment_emoji(sentiment):
    """Get emoji for sentiment"""
    emojis = {
        'positive': '😊',
        'negative': '😞', 
        'neutral': '😐'
    }
    return emojis.get(sentiment, '🤔')

def get_confidence_color(confidence):
    """Get color based on confidence score"""
    if confidence > 0.7:
        return '#10b981'  # Green
    elif confidence > 0.5:
        return '#f59e0b'  # Yellow
    else:
        return '#ef4444'  # Red

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
    if not model or not vectorizer:
        return jsonify({'error': 'Model not loaded'})
    
    data = request.get_json()
    text = data.get('text', '').strip()
    
    if not text:
        return jsonify({'error': 'No text provided'})
    
    if len(text) < 3:
        return jsonify({'error': 'Text too short'})
    
    try:
        # Clean and vectorize text
        cleaned_text = clean_text(text)
        text_vectorized = vectorizer.transform([cleaned_text])
        
        # Predict sentiment
        prediction = model.predict(text_vectorized)[0]
        probabilities = model.predict_proba(text_vectorized)[0]
        
        # Get confidence score
        confidence = max(probabilities)
        confidence_percent = round(confidence * 100, 2)
        
        # Get class probabilities
        classes = model.classes_
        probabilities_dict = {cls: round(prob * 100, 2) for cls, prob in zip(classes, probabilities)}
        
        return jsonify({
            'sentiment': prediction,
            'confidence': confidence_percent,
            'emoji': get_sentiment_emoji(prediction),
            'color': get_confidence_color(confidence),
            'probabilities': probabilities_dict,
            'cleaned_text': cleaned_text
        })
        
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'})

@app.route('/retrain', methods=['POST'])
def retrain_model():
    """Endpoint to retrain model (simplified)"""
    try:
        global model, vectorizer  # ✅ move this to the top
        
        from model_training import train_model
        model, vectorizer, accuracy = train_model()
        
        # ✅ no need to reassign again
        return jsonify({
            'message': f'Model retrained successfully! Accuracy: {accuracy:.2f}',
            'accuracy': round(accuracy, 2)
        })
    except Exception as e:
        return jsonify({'error': f'Retraining failed: {str(e)}'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)