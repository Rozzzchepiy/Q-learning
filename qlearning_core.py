import numpy as np
import random

class GridEnvironment:
    def __init__(self, width=10, height=10, start=(0, 0), goal=(9, 9), obstacles=None):
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal
        self.obstacles = set(obstacles) if obstacles else set()
        self.agent_pos = self.start
        self.action_space = [0, 1, 2, 3]

    def reset(self):
        self.agent_pos = self.start
        return self.agent_pos

    def step(self, action):
        x, y = self.agent_pos

        if action == 0:   y -= 1
        elif action == 1: x += 1
        elif action == 2: y += 1
        elif action == 3: x -= 1

        x = max(0, min(self.width - 1, x))
        y = max(0, min(self.height - 1, y))
        new_pos = (x, y)

        if new_pos in self.obstacles:
            return self.agent_pos, -5, False

        self.agent_pos = new_pos

        if new_pos == self.goal:
            return new_pos, 100, True

        return new_pos, -1, False


class QLearningAgent:
    def __init__(self, width, height, alpha=0.1, gamma=0.9,
                 epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.q_table = np.zeros((width, height, 4))

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.choice([0, 1, 2, 3])
        x, y = state
        return int(np.argmax(self.q_table[x, y]))

    def learn(self, state, action, reward, next_state, done):
        x, y = state
        nx, ny = next_state
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * np.max(self.q_table[nx, ny])
        td_error = td_target - self.q_table[x, y, action]
        self.q_table[x, y, action] += self.alpha * td_error

    def update_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def get_best_path(self, env, max_steps=200):
        """
        Збирає оптимальний шлях БЕЗ зміни стану env.
        Повертає (path, reached_goal).
        ВИПРАВЛЕННЯ: використовує локальну змінну pos замість env.agent_pos,
        щоб не псувати стан середовища і не зациклюватись нескінченно.
        """
        pos = env.start
        path = [pos]
        visited = {pos}  # ВИПРАВЛЕННЯ: відстежуємо відвідані стани — розриваємо петлі

        for _ in range(max_steps):
            if pos == env.goal:
                return path, True

            x, y = pos
            action = int(np.argmax(self.q_table[x, y]))

            # Симулюємо крок локально (без зміни env)
            nx, ny = x, y
            if action == 0:   ny -= 1
            elif action == 1: nx += 1
            elif action == 2: ny += 1
            elif action == 3: nx -= 1

            nx = max(0, min(env.width - 1, nx))
            ny = max(0, min(env.height - 1, ny))
            new_pos = (nx, ny)

            if new_pos in env.obstacles:
                new_pos = pos  # залишаємось на місці

            path.append(new_pos)

            if new_pos in visited:
                # Петля — навчання недостатнє, зупиняємось
                return path, False

            visited.add(new_pos)
            pos = new_pos

        return path, False