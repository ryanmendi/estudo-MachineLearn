import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt 
from tensorflow.keras.callbacks import EarlyStopping   

# carregar dados de treinamento e teste 
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# normalizar os dados
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


# construir o modelo
model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(10, activation="softmax"),

])

# compilar o modelo
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
# configurar o EarlyStopping
early_stop = EarlyStopping(
    monitor="val_loss", 
    patience=3, 
    restore_best_weights=True
    )

# treinar o modelo
history = model.fit(
    x_train,
    y_train,
    epochs=20, 
    validation_split=0.2,
    callbacks=[early_stop],
    batch_size=64
    )



# avaliar o modelo
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.4f}")

# plotar a acurácia de treinamento e validação
plt.plot(history.history["accuracy"], label="Acurácia de Treinamento")

# plotar a acurácia de validação
plt.plot(history.history["val_accuracy"], label="Acurácia de Validação")


# configurar o gráfico
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(['train', 'val'])
plt.show()