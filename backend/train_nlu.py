import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Example intents
intents = {
    "intents": [
        {"tag": "greeting", "patterns": ["hello", "hi", "hey"]},
        {"tag": "check_balance", "patterns": ["what is my balance", "check my wallet","check balance", "check my wallet", "what is my balance"]},
        {"tag": "spending_analysis", "patterns": ["analyze spending", "predict my expenses"]}
    ]
}

# Prepare data
texts = []
labels = []
for intent in intents['intents']:
    for pattern in intent['patterns']:
        texts.append(pattern)
        labels.append(intent['tag'])

tokenizer = Tokenizer(num_words=1000)
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
max_len = max(len(seq) for seq in sequences)
X = pad_sequences(sequences, maxlen=max_len, padding='post')

label_map = {label: i for i, label in enumerate(set(labels))}
y = np.array([label_map[label] for label in labels])

# Save tokenizer and label map
with open('models/tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
with open('models/label_map.pkl', 'wb') as f:
    pickle.dump(label_map, f)

# Build model
model = Sequential()
model.add(Embedding(input_dim=1000, output_dim=16, input_length=max_len))
model.add(LSTM(32))
model.add(Dropout(0.2))
model.add(Dense(len(label_map), activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X, y, epochs=200, verbose=0)

# Save model
model.save('models/nlu_model.h5')
print("✅ NLU model trained and saved!")
