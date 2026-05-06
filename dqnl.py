import gymnasium as gym
import numpy as np
import tensorflow as tf
from tensorflow import keras
from collections import deque
import random

# ambiente
env = gym.make("LunarLander-v3")

# parâmetros
gamma = 0.9 #desconto
epsilon = 1.0 #exploração
epsilon_decay = 0.997 #decay da exploração
epsilon_min = 0.01 #exploração mínima
learning_rate = 0.001 #taxa de aprendizado
batch_size = 32 #tamanho do batch para treino
memory = deque(maxlen=50000) #memória de replay, armazena as experiências do agente para treino posterior. O maxlen define o tamanho máximo da memória, garantindo que as experiências mais antigas sejam descartadas quando a memória estiver cheia.

# modelo
def create_model():
    return keras.Sequential([
        keras.layers.Input(shape=(8,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(4, activation='linear')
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
        return random.randrange(4)
    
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
    state = np.reshape(state, [1, 8])

    for time in range(200):  # reduzido para acelerar
        action = act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        if done and reward < 0:
            reward = -100  # penaliza falhas

        next_state = np.reshape(next_state, [1, 8])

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
model.save("lunarlander.keras")
print("Modelo salvo!")

# teste

env = gym.make("LunarLander-v3", render_mode="human")

state, _ = env.reset()
state = np.reshape(state, [1, 8])

epsilon = 0  # sem aleatoriedade

for step in range(500):
    action = np.argmax(model(state, training=False)[0])

    next_state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated

    state = np.reshape(next_state, [1, 8])

    if done:
        print(f"Terminou em {step} passos")
        break

env.close()



# DQN é uma extensão do Q-learning que utiliza redes neurais para aproximar a função Q, permitindo lidar com ambientes de alta dimensionalidade. Ele mantém uma rede principal para estimar os valores Q e uma rede alvo para estabilizar o treinamento. O agente armazena suas experiências em uma memória de replay e treina a rede principal usando mini-batches dessas experiências, o que ajuda a quebrar a correlação entre as amostras e melhora a eficiência do aprendizado.
# O código acima implementa um agente DQN para o ambiente LunarLander-v3. Ele define a arquitetura da rede neural, os hiperparâmetros, e as funções para armazenar experiências, escolher ações e treinar o modelo. O agente é treinado por 1000 episódios, e após o treinamento, o modelo é salvo e testado em um ambiente renderizado.
# O DQN é uma abordagem poderosa para resolver problemas de controle em ambientes complexos, e é amplamente utilizado em várias aplicações de aprendizado por reforço.