import os
import string
import numpy as np
from collections import Counter

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

print("=" * 60)
print("LSTM Text Generation - Shakespeare")
print("=" * 60)

DATA_PATH = "shakespeare.txt"
SEQ_LENGTH = 50
EMBEDDING_DIM = 64
LSTM_UNITS = 64
BATCH_SIZE = 128
EPOCHS = 10
SKIP_TRAINING = True  # Set to True to skip training and just generate text

print("\n[1] Loading and Preprocessing Data...")

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    text = f.read()

start_idx = text.find("*** START OF THE PROJECT GUTENBERG EBOOK")
if start_idx != -1:
    start_idx = text.find("\n", start_idx)
    if start_idx != -1:
        text = text[start_idx + 1:]

end_idx = text.find("*** END OF THE PROJECT GUTENBERG EBOOK")
if end_idx != -1:
    text = text[:end_idx]

print(f"Raw text length: {len(text)}")

text = text.lower()

translator = str.maketrans('', '', string.punctuation)
text = text.translate(translator)

text = ''.join(c for c in text if c.isalnum() or c == ' ' or c == '\n')

text = text.replace('\n', ' ')

while '  ' in text:
    text = text.replace('  ', ' ')

text = text.strip()

print(f"Cleaned text length: {len(text)}")

MAX_TEXT_LENGTH = 500000
text = text[:MAX_TEXT_LENGTH]

print(f"Using first {len(text)} characters for training")
print(f"Sample text (first 200 chars): {text[:200]}...")

chars = sorted(list(set(text)))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}

vocab_size = len(chars)
print(f"Vocabulary size: {vocab_size}")

sequences = []
next_chars = []

for i in range(0, len(text) - SEQ_LENGTH, 1):
    sequences.append(text[i:i + SEQ_LENGTH])
    next_chars.append(text[i + SEQ_LENGTH])

print(f"Number of sequences: {len(sequences)}")

X = np.zeros((len(sequences), SEQ_LENGTH), dtype=np.int32)
y = np.zeros((len(sequences), vocab_size), dtype=np.int32)

for i, seq in enumerate(sequences):
    for j, char in enumerate(seq):
        X[i, j] = char_to_idx[char]
    y[i, char_to_idx[next_chars[i]]] = 1

split_idx = int(len(X) * 0.9)
X_train, X_val = X[:split_idx], X[split_idx:]
y_train, y_val = y[:split_idx], y[split_idx:]

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")

print("\n[2] Building LSTM Model...")

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM),
    LSTM(LSTM_UNITS),
    Dropout(0.2),
    Dense(vocab_size, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

print("\n[3] Training Model...")

callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
    ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True, verbose=1)
]

import sys
import io

print("\n[3] Starting Training...")

if SKIP_TRAINING and os.path.exists('best_model.keras'):
    print("Skipping training - loading existing model...")
    model.build(input_shape=(None, SEQ_LENGTH))
    model.load_weights('best_model.keras')
    history = type('obj', (object,), {'history': {'loss': [], 'val_loss': []}})()
else:
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=2
    )

print("\n[4] Generating Text...")

model.load_weights('best_model.keras')

def generate_text(seed_text, num_chars=500, temperature=0.8):
    if len(seed_text) > SEQ_LENGTH:
        seed_text = seed_text[:SEQ_LENGTH]
    if len(seed_text) < SEQ_LENGTH:
        seed_text = seed_text.center(SEQ_LENGTH)
    generated = seed_text
    for _ in range(num_chars):
        x_pred = np.zeros((1, SEQ_LENGTH), dtype=np.int32)
        for i, char in enumerate(seed_text[-SEQ_LENGTH:]):
            if char in char_to_idx:
                x_pred[0, i] = char_to_idx[char]
        preds = model.predict(x_pred, verbose=0)[0]
        preds = np.log(preds + 1e-10) / temperature
        preds = np.exp(preds) / np.sum(np.exp(preds))
        next_idx = np.random.choice(vocab_size, p=preds)
        next_char = idx_to_char[next_idx]
        generated += next_char
        seed_text = seed_text[1:] + next_char
    return generated

print("\n" + "=" * 60)
print("GENERATED TEXT OUTPUTS")
print("=" * 60)

seed_inputs = ["to be or not to be", "shall i compare thee", "all the worlds a stage"]
for i, seed in enumerate(seed_inputs, 1):
    print(f"\n--- Seed {i}: '{seed}' ---")
    result = generate_text(seed, num_chars=300, temperature=0.8)
    print(result)
    print()

print("\n[5] Experiment: Different Temperature Values")
seed = "to be or not to be"
for temp in [0.5, 1.0, 1.5]:
    print(f"\n--- Temperature = {temp} ---")
    result = generate_text(seed, num_chars=200, temperature=temp)
    print(result[:300])

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
print(f"\nDataset: Shakespeare's Complete Works")
print(f"Source: https://www.gutenberg.org/files/100/100-0.txt")
print(f"\nModel: {LSTM_UNITS} LSTM units, {SEQ_LENGTH} char sequences")
print("\nDone!")
