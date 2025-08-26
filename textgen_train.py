# textgen_train.py

import tensorflow as tf
import numpy as np
import os

# 1. Load Text
with open("shakespeare.txt", "r", encoding='utf-8') as f:
    text = f.read()

print(f"Text length: {len(text)} characters")

# 2. Character Mapping
vocab = sorted(set(text))
char2idx = {u: i for i, u in enumerate(vocab)}
idx2char = np.array(vocab)

text_as_int = np.array([char2idx[c] for c in text])

# 3. Sequence Creation
seq_length = 100
char_dataset = tf.data.Dataset.from_tensor_slices(text_as_int)
sequences = char_dataset.batch(seq_length + 1, drop_remainder=True)

def split_input_target(chunk):
    return chunk[:-1], chunk[1:]

dataset = sequences.map(split_input_target)

# 4. Batch Preparation
BATCH_SIZE = 64
BUFFER_SIZE = 10000
dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE, drop_remainder=True)

# 5. Model Parameters
vocab_size = len(vocab)
embedding_dim = 256
rnn_units = 1024

# 6. Build Model
def build_model(vocab_size, embedding_dim, rnn_units, batch_size):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(None,)),
        tf.keras.layers.Embedding(vocab_size, embedding_dim),
        tf.keras.layers.LSTM(rnn_units, return_sequences=True),
        tf.keras.layers.Dense(vocab_size)
    ])

model = build_model(vocab_size, embedding_dim, rnn_units, BATCH_SIZE)

# 7. Loss Function
def loss(labels, logits):
    return tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)

model.compile(optimizer='adam', loss=loss)
model.summary()

# 8. Checkpoint Setup
checkpoint_dir = './checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)

# Save latest weights manually after training
final_weights_path = os.path.join(checkpoint_dir, "textgen.weights.h5")

# 9. Train Model
EPOCHS = 20
history = model.fit(dataset, epochs=EPOCHS)

# 10. Save Final Weights
model.save_weights(final_weights_path)
print(f"✅ Weights saved to {final_weights_path}")
