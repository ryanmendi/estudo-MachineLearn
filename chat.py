import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# dados
sentences = [
    "oi",
    "ola",
    "bom dia",
    "tchau",
    "ate logo",
    "qual seu nome?",
    "quem é você?",
    "como está o clima hoje?",
    "vai chover amanhã?",
    "eae",
    "flw",
    "fala ai"
]

labels = [0, 0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 0]  # 0 = saudação, 1 = despedida, 2 = pergunta # 3 = outra categoria (clima)

# tokenização
tokenizer = Tokenizer(num_words=100)
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences)

# padding (mesmo tamanho)
padded = pad_sequences(sequences, padding='post')

# modelo
model = keras.Sequential([
    keras.layers.Embedding(input_dim=100, output_dim=32, input_length=padded.shape[1]),
    keras.layers.Flatten(),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(4, activation='softmax')
])

# compilar
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# treinar
model.fit(padded, np.array(labels), epochs=100)

# testar
test = ["fala ai"]
test_seq = tokenizer.texts_to_sequences(test)
test_pad = pad_sequences(test_seq, maxlen=padded.shape[1], padding='post')

prediction = model.predict(test_pad)
print("Classe prevista:", np.argmax(prediction))