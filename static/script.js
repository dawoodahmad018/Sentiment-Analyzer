class SentimentAnalyzer {
    constructor() {
        this.initializeEventListeners();
    }

    initializeEventListeners() {
        // Analyze button
        document.getElementById('analyzeBtn').addEventListener('click', () => {
            this.analyzeSentiment();
        });

        // Clear button
        document.getElementById('clearBtn').addEventListener('click', () => {
            this.clearInput();
        });

        // Enter key to analyze
        document.getElementById('textInput').addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && e.ctrlKey) {
                this.analyzeSentiment();
            }
        });

        // Example buttons
        document.querySelectorAll('.example-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const text = e.target.getAttribute('data-text');
                document.getElementById('textInput').value = text;
                this.analyzeSentiment();
            });
        });

        // Retrain model button
        document.getElementById('retrainBtn').addEventListener('click', () => {
            this.retrainModel();
        });
    }

    async analyzeSentiment() {
        const textInput = document.getElementById('textInput');
        const text = textInput.value.trim();

        if (!text) {
            this.showError('Please enter some text to analyze');
            return;
        }

        if (text.length < 3) {
            this.showError('Text must be at least 3 characters long');
            return;
        }

        this.showLoading();
        this.hideError();
        this.hideResult();

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text: text })
            });

            const data = await response.json();

            if (data.error) {
                this.showError(data.error);
                return;
            }

            this.displayResult(data);
            
        } catch (error) {
            this.showError('Network error: Could not connect to server');
            console.error('Error:', error);
        }
    }

    displayResult(data) {
        this.hideLoading();
        
        // Update sentiment card
        document.getElementById('sentimentEmoji').textContent = data.emoji;
        document.getElementById('sentimentText').textContent = 
            data.sentiment.charAt(0).toUpperCase() + data.sentiment.slice(1);
        document.getElementById('confidenceValue').textContent = data.confidence + '%';
        document.getElementById('confidenceValue').style.color = data.color;
        
        // Update probabilities
        const probItems = document.querySelectorAll('.prob-item');
        probItems.forEach(item => {
            const sentiment = item.querySelector('span:first-child').textContent.toLowerCase();
            const probValue = item.querySelector('.prob-value');
            const probFill = item.querySelector('.prob-fill');
            
            const probability = data.probabilities[sentiment] || 0;
            
            probValue.textContent = probability + '%';
            probFill.style.width = probability + '%';
            
            // Add animation delay for each bar
            setTimeout(() => {
                probFill.style.transition = 'width 1s ease';
            }, 100);
        });
        
        // Update cleaned text
        document.getElementById('cleanedText').textContent = data.cleaned_text || 'No processing needed';
        
        this.showResult();
    }

    async retrainModel() {
        const btn = document.getElementById('retrainBtn');
        const originalText = btn.textContent;
        
        btn.textContent = 'Training...';
        btn.disabled = true;

        try {
            const response = await fetch('/retrain', {
                method: 'POST'
            });

            const data = await response.json();

            if (data.error) {
                alert('Error: ' + data.error);
            } else {
                alert(data.message);
            }
            
        } catch (error) {
            alert('Error retraining model: ' + error.message);
        } finally {
            btn.textContent = originalText;
            btn.disabled = false;
        }
    }

    clearInput() {
        document.getElementById('textInput').value = '';
        this.hideResult();
        this.hideError();
    }

    showLoading() {
        document.getElementById('loading').classList.remove('hidden');
    }

    hideLoading() {
        document.getElementById('loading').classList.add('hidden');
    }

    showResult() {
        document.getElementById('result').classList.remove('hidden');
    }

    hideResult() {
        document.getElementById('result').classList.add('hidden');
    }

    showError(message) {
        const errorDiv = document.getElementById('error');
        document.getElementById('errorText').textContent = message;
        errorDiv.classList.remove('hidden');
        this.hideLoading();
    }

    hideError() {
        document.getElementById('error').classList.add('hidden');
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new SentimentAnalyzer();
});