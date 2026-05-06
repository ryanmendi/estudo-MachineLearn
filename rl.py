import gymnasium as gym
import numpy as np

env = gym.make("FrozenLake-v1", is_slippery=False)

# tabela Q (estado x ação)
q_table = np.zeros((env.observation_space.n, env.action_space.n))

# hiperparâmetros
alpha = 0.1      # taxa de aprendizado
gamma = 0.99     # fator de desconto
epsilon = 1.0    # exploração
epsilon_decay = 0.995
epsilon_min = 0.01

episodes = 20000


for episode in range(episodes):
    state, _ = env.reset()
    done = False

    while not done:
        # exploração vs exploração
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, done, _, _ = env.step(action)

        # atualização Q-learning
        q_table[state, action] = q_table[state, action] + alpha * (
            reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
        )

        state = next_state
# Testando o agente treinado
state, _ = env.reset()

for step in range(50):
    action = np.argmax(q_table[state])

    next_state, reward, done, _, _ = env.step(action)

    print(f"Estado: {state} → Ação: {action} → Próximo: {next_state}")

    state = next_state  # 🔥 ESSA LINHA É A MAIS IMPORTANTE

    if done:
        print("Terminou! Reward:", reward)
        break
    
    # diminuir exploração
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

#print("Treinamento concluído!")
#print(q_table)