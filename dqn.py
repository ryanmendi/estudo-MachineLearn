import gymnasium as gym
import numpy as np
import tensorflow as tf
from tensorflow import keras
from collections import deque
import random

# ambiente
env = gym.make("CartPole-v1")

# parâmetros
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.997
epsilon_min = 0.01
learning_rate = 0.001
batch_size = 32
memory = deque(maxlen=2000)

# modelo
def create_model():
    return keras.Sequential([
        keras.layers.Input(shape=(4,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(2, activation='linear')
    ])

model = create_model()
target_model = create_model()
target_model.set_weights(model.get_weights())

model.compile(loss='mse', optimizer=keras.optimizers.Adam(learning_rate=learning_rate))

# memória
def remember(state, action, reward, next_state, done):
    memory.append((state, action, reward, next_state, done))

# ação (epsilon-greedy)
def act(state):
    global epsilon
    if np.random.rand() <= epsilon:
        return random.randrange(2)
    
    q_values = model(state, training=False)
    return np.argmax(q_values[0])

# treino
def replay():
    global epsilon

    if len(memory) < batch_size:
        return

    batch = random.sample(memory, batch_size)

    states = np.array([x[0][0] for x in batch])
    next_states = np.array([x[3][0] for x in batch])

    targets = model(states, training=False).numpy()
    next_q_main = model(next_states, training=False).numpy()
    next_q_target = target_model(next_states, training=False).numpy()

    for i, (state, action, reward, next_state, done) in enumerate(batch):
        if done:
            targets[i][action] = reward
        else:
            best_next_action = np.argmax(next_q_main[i])
            targets[i][action] = reward + gamma * next_q_target[i][best_next_action]

    model.fit(states, targets, epochs=1, verbose=0)

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

# treino principal
episodes = 300

for e in range(episodes):
    state, _ = env.reset()
    state = np.reshape(state, [1, 4])

    for time in range(200):  # reduzido para acelerar
        action = act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        reward = reward if not done else -100

        next_state = np.reshape(next_state, [1, 4])

        remember(state, action, reward, next_state, done)

        state = next_state

        # treina menos vezes para acelerar
        if time % 4 == 0:
            replay()

        if done:
            print(f"Episódio: {e}/{episodes}, Tempo: {time}, Epsilon: {epsilon:.2f}")
            break

    # atualiza target model 
    if e % 10 == 0:
        target_model.set_weights(model.get_weights())

# salvar modelo
model.save("cartpole.keras")
print("Modelo salvo!")

# teste

env = gym.make("CartPole-v1", render_mode="human")

state, _ = env.reset()
state = np.reshape(state, [1, 4])

epsilon = 0  # sem aleatoriedade

for step in range(500):
    action = np.argmax(model(state, training=False)[0])

    next_state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated

    state = np.reshape(next_state, [1, 4])

    if done:
        print(f"Terminou em {step} passos")
        break

env.close()


# DQN é uma extensão do Q-learning que utiliza redes neurais para aproximar a função Q, permitindo lidar com ambientes de alta dimensionalidade. Ele mantém uma rede principal para estimar os valores Q e uma rede alvo para estabilizar o treinamento. O agente armazena suas experiências em uma memória de replay e treina a rede principal usando mini-batches dessas experiências, o que ajuda a quebrar a correlação entre as amostras e melhora a eficiência do aprendizado.
# O código acima implementa um agente DQN para o ambiente CartPole-v1. Ele define a arquitetura da rede neural, os hiperparâmetros, e as funções para armazenar experiências, escolher ações e treinar o modelo. O agente é treinado por 300 episódios, e após o treinamento, o modelo é salvo e testado em um ambiente renderizado.
# O DQN é uma abordagem poderosa para resolver problemas de controle em ambientes complexos, e é amplamente utilizado em várias aplicações de aprendizado por reforço.