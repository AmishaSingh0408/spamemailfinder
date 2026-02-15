
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Settings (must match training)
MAX_LEN = 100

print("="*60)
print("SPAM EMAIL CLASSIFIER - PREDICTION")
print("="*60)

# ===== LOAD MODEL =====
print("\nLoading model and tokenizer...")

try:
    model = load_model('spam_classifier_model.h5')
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    print("✓ Model loaded successfully!")
except:
    print("❌ Error: Model files not found!")
    print("Please run train.py first to create the model.")
    exit()

# ===== PREDICTION FUNCTION =====
def predict_spam(email_text):
    """Predict if email is spam or ham"""
    # Convert to sequence
    seq = tokenizer.texts_to_sequences([email_text])
    padded = pad_sequences(seq, maxlen=MAX_LEN)
    
    # Predict
    prob = model.predict(padded, verbose=0)[0][0]
    
    # Classify
    is_spam = prob > 0.5
    label = "SPAM" if is_spam else "HAM"
    
    return {
        'text': email_text,
        'prediction': label,
        'spam_probability': float(prob),
        'confidence': float(max(prob, 1-prob))
    }

# ===== TEST EMAILS =====
print("\n" + "="*60)
print("TESTING PREDICTIONS")
print("="*60)

test_emails = [
    "Congratulations! You've won a FREE iPhone! Click here to claim!",
    "Hi Sarah, can you send me the meeting notes from yesterday?",
    "URGENT! Your account will be closed! Verify NOW!",
    "Thanks for the report. Let's discuss it tomorrow.",
    "Make $5000 a week from home! Easy money!",
    "The project deadline has been extended to Friday.",
]

for i, email in enumerate(test_emails, 1):
    result = predict_spam(email)
    
    print(f"\n--- Email {i} ---")
    print(f"Text: {result['text']}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Spam Probability: {result['spam_probability']:.2%}")

# ===== INTERACTIVE MODE =====
print("\n" + "="*60)
print("INTERACTIVE MODE")
print("="*60)
print("\nType an email to classify (or 'quit' to exit):\n")

while True:
    user_input = input("Enter email: ").strip()
    
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("\nGoodbye!")
        break
    
    if not user_input:
        print("Please enter some text.\n")
        continue
    
    result = predict_spam(user_input)
    print(f"\n>>> Prediction: {result['prediction']}")
    print(f">>> Confidence: {result['confidence']:.2%}\n")
