import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers 

# dados 
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# normalizar os dados
X_train = X_train / 255.0 
X_test = X_test / 255.0

# Dimensionar os dados para o modelo
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# construir o modelo
model = keras.Sequential([

    layers.Conv2D(128, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)), 

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    
    layers.Dense(128, activation='relu'),
    #dropout = layers.Dropout(0.5),

    layers.Dense(10, activation='softmax')

])

# compilar o modelo
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# treinar o modelo
model.fit(X_train, y_train, 
          epochs=10,  
          validation_split=0.2,
          batch_size=128
          )

# avaliar o modelo
loss, acc = model.evaluate(X_test, y_test)
print(f"Test accuracy: {acc:.4f}")