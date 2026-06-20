import numpy as np
import json
import pickle
import os
import random
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download required NLTK packages
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('stopwords')

# Import Knowledge Base and functions from Task 1
from chatbot import KNOWLEDGE_BASE, regex_match

# 1. ADVANCED NLP PREPROCESSING
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def advanced_preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

# 2. BUILD DATASET
X_raw = []
X_proc = []
y = []

for entry in KNOWLEDGE_BASE:
    if entry['tag'] == 'unknown':
        continue
    for pattern in entry['patterns']:
        X_raw.append(pattern)
        X_proc.append(advanced_preprocess(pattern))
        y.append(entry['tag'])

# 3. TF-IDF VECTORIZATION
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, analyzer='word')
X_tfidf = tfidf.fit_transform(X_proc)

# 4. TRAIN LOGISTIC REGRESSION FOR EVALUATION
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Use a small test size split to ensure stratification fits minimal classes
X_tr, X_te, y_tr, y_te = train_test_split(
    X_tfidf, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

lr_clf = LogisticRegression(max_iter=500, random_state=42)
lr_clf.fit(X_tr, y_tr)
lr_preds = lr_clf.predict(X_te)

# 5. COSINE SIMILARITY INTENT DETECTION
def predict_intent_cosine(user_input, threshold=0.25):
    processed = advanced_preprocess(user_input)
    user_vector = tfidf.transform([processed])
    
    similarities = cosine_similarity(user_vector, X_tfidf)[0]
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]
    best_tag = y[best_idx]
    
    print(f'[Debug] Best match: "{X_raw[best_idx]}" | Score: {best_score:.3f} | Tag: {best_tag}')
    
    if best_score < threshold:
        best_tag = 'unknown'
        
    for entry in KNOWLEDGE_BASE:
        if entry['tag'] == best_tag:
            return best_tag, random.choice(entry['responses']), best_score
            
    for entry in KNOWLEDGE_BASE:
        if entry['tag'] == 'unknown':
            return 'unknown', random.choice(entry['responses']), 0.0

# 6. FULL NLP CHAT LOOP
def nlp_chat():
    print("=" * 60)
    print(" CollegeBot: NLP Edition AI-Powered Assistant")
    print(" Main Flow Services and Technologies Pvt. Ltd.")
    print("=" * 60)
    print('Ask me anything about the college! Type "bye" to exit.\n')
    
    turn = 0
    while True:
        user_input = input('You: ').strip()
        if not user_input:
            continue
            
        turn += 1
        tag, response, score = predict_intent_cosine(user_input)
        
        if score < 0.15:
            tag2, response = regex_match(user_input)
            print(f'[Switched to rule-based: tag={tag2}]')
        else:
            print(f'[NLP detected intent: {tag}, confidence: {score:.2f}]')
            
        print(f'Bot: {response}\n')
        
        if tag == 'farewell':
            print(f"Session complete. Total turns: {turn}")
            break

# 7. MODEL SAVE/LOAD
MODEL_PATH = 'chatbot_tfidf.pkl'
ENCODER_PATH = 'chatbot_encoder.pkl'
LABELS_PATH = 'chatbot_labels.pkl'

def save_model():
    with open(MODEL_PATH, 'wb') as f: pickle.dump(tfidf, f)
    with open(ENCODER_PATH, 'wb') as f: pickle.dump(lr_clf, f)
    with open(LABELS_PATH, 'wb') as f: pickle.dump((X_tfidf, y, X_raw), f)
    print("Model saved successfully!")

# 8. PERFORMANCE VISUALIZATION
def generate_metrics():
    y_pred_labels = le.inverse_transform(lr_preds)
    y_true_labels = le.inverse_transform(y_te)
    unique_tags = sorted(list(set(y)))
    
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=unique_tags)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=unique_tags, yticklabels=unique_tags)
    plt.title('Chatbot Intent Classification Confusion Matrix', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('True Intent', fontsize=11)
    plt.xlabel('Predicted Intent', fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('chatbot_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f'\nFinal Training Split Accuracy: {accuracy_score(y_te, lr_preds):.4f}')

if __name__ == "__main__":
    save_model()
    generate_metrics()
    # Start chat loop
    nlp_chat()
