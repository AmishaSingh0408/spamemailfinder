
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

# Deep Learning
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

# Settings
MAX_WORDS = 5000  # Vocabulary size
MAX_LEN = 100  # Max email length
EMBEDDING_DIM = 128
LSTM_UNITS = 64
EPOCHS = 10
BATCH_SIZE = 32

print("="*60)
print("SPAM EMAIL CLASSIFIER - LSTM")
print("="*60)

# ===== STEP 1: CREATE SAMPLE DATA =====
print("\nStep 1: Creating sample dataset...")

spam_emails = [
    "Congratulations! You've won $1000! Click here now!",
    "WINNER! Free iPhone! Claim your prize immediately!",
    "Make money fast! Work from home! $5000/week!",
    "URGENT: Your account suspended! Verify now!",
    "Click here for amazing deals! Limited time only!",
    "You've been selected for a FREE vacation!",
    "Claim your lottery winnings now! $10,000!",
    "Buy cheap meds online! No prescription needed!",
    "Earn cash from home! Easy money!",
    "Free gift card! Click to redeem now!"
] * 50  # Repeat for more data

ham_emails = [
    "Hi, can we meet tomorrow at 3pm?",
    "Thanks for sending the report. Looks good!",
    "Let's schedule a call to discuss the project.",
    "The meeting has been moved to next Tuesday.",
    "Please review the attached document.",
    "I'll send you the files by end of day.",
    "Can you provide an update on the task?",
    "Great work on the presentation!",
    "Let me know when you're available.",
    "I've completed the review. Here's my feedback."
] * 50  # Repeat for more data

# Combine data
all_emails = spam_emails + ham_emails
all_labels = [1] * len(spam_emails) + [0] * len(ham_emails)  # 1=spam, 0=ham

print(f"Total emails: {len(all_emails)}")
print(f"Spam emails: {sum(all_labels)}")
print(f"Ham emails: {len(all_labels) - sum(all_labels)}")

# ===== STEP 2: SPLIT DATA =====
print("\nStep 2: Splitting into train/test sets...")

X_train, X_test, y_train, y_test = train_test_split(
    all_emails, all_labels, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# ===== STEP 3: TOKENIZE TEXT =====
print("\nStep 3: Converting text to numbers...")

tokenizer = Tokenizer(num_words=MAX_WORDS)
tokenizer.fit_on_texts(X_train)

# Convert to sequences
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# Pad sequences
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN)

print(f"Sequence shape: {X_train_pad.shape}")

# ===== STEP 4: BUILD LSTM MODEL =====
print("\nStep 4: Building LSTM model...")

model = Sequential([
    Embedding(MAX_WORDS, EMBEDDING_DIM, input_length=MAX_LEN),
    LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.2),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ===== STEP 5: TRAIN MODEL =====
print("\nStep 5: Training model...")

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    X_train_pad, np.array(y_train),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ===== STEP 6: EVALUATE MODEL =====
print("\nStep 6: Evaluating model...")

# Predictions
y_pred_prob = model.predict(X_test_pad)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

# Metrics
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# ===== STEP 7: SAVE MODEL =====
print("\nStep 7: Saving model...")

model.save('spam_classifier_model.h5')
with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

print("✓ Model saved: spam_classifier_model.h5")
print("✓ Tokenizer saved: tokenizer.pkl")

# ===== STEP 8: TEST ON NEW EMAILS =====
print("\nStep 8: Testing on new emails...")

test_emails = [
    "WINNER! You won $10,000! Click NOW!",
    "Hey, let's meet for coffee tomorrow?",
    "FREE MONEY! Click here to claim!",
    "Can you send me the project files?"
]

for email in test_emails:
    seq = tokenizer.texts_to_sequences([email])
    padded = pad_sequences(seq, maxlen=MAX_LEN)
    prob = model.predict(padded, verbose=0)[0][0]
    label = "SPAM" if prob > 0.5 else "HAM"
    print(f"\nEmail: {email}")
    print(f"Prediction: {label} (confidence: {prob:.4f})")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
