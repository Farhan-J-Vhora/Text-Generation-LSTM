# textgen_generate.py

import tensorflow as tf
import numpy as np
import os

# Load text and vocab
with open("shakespeare.txt", "r", encoding='utf-8') as f:
    text = f.read()

vocab = sorted(set(text))
char2idx = {u: i for i, u in enumerate(vocab)}
idx2char = np.array(vocab)
vocab_size = len(vocab)

# Model parameters
embedding_dim = 256
rnn_units = 1024

# Build model (non-stateful for generation)
def build_model(vocab_size, embedding_dim, rnn_units):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(None,)),
        tf.keras.layers.Embedding(vocab_size, embedding_dim),
        tf.keras.layers.LSTM(rnn_units, return_sequences=True),
        tf.keras.layers.Dense(vocab_size)
    ])

# Load model and weights
model = build_model(vocab_size, embedding_dim, rnn_units)

checkpoint_path = os.path.join("checkpoints", "textgen.weights.h5")
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError("❌ Checkpoint not found. Please train the model first.")
model.load_weights(checkpoint_path)
print("✅ Model weights loaded successfully.")

# Generate text function
def generate_text(model, start_string, num_generate=500, temperature=1.0):
    input_eval = [char2idx.get(s, 0) for s in start_string]
    input_eval = tf.expand_dims(input_eval, 0)
    text_generated = []

    for _ in range(num_generate):
        predictions = model(input_eval)
        predictions = tf.squeeze(predictions, 0)
        predictions = predictions / temperature

        predicted_id = tf.random.categorical(predictions, num_samples=1)[-1, 0].numpy()

        input_eval = tf.expand_dims([predicted_id], 0)
        text_generated.append(idx2char[predicted_id])

    return start_string + ''.join(text_generated)

# Run it
start_string = "Once upon a time"
generated = generate_text(model, start_string, num_generate=500, temperature=0.8)

print("\n📝 Generated Text:\n")
print(generated)
