import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import threading
import time
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap

from qlearning_core import GridEnvironment, QLearningAgent

class RobotNavApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Навігація мобільного робота (Q-learning)")
        self.root.geometry("1100x700")

        self.grid_size = 10
        self.start_pos = (0, 0)
        self.goal_pos = (9, 9)
        self.obstacles = [(3, 3), (3, 4), (3, 5), (3, 6),
                          (7, 1), (7, 2), (7, 3),
                          (6, 7), (7, 7), (8, 7)]

        self.env = GridEnvironment(self.grid_size, self.grid_size,
                                   self.start_pos, self.goal_pos, self.obstacles)
        self.agent = QLearningAgent(self.grid_size, self.grid_size)

        self.is_training = False
        self.stop_flag = False
        self.rewards_history = []
        self.steps_history = []
        self._anim_after_id = None
        self.training_duration = 0.0

        self.setup_ui()
        self.draw_environment()

    def setup_ui(self):
        left_panel = ttk.Frame(self.root, width=300, padding=10)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(left_panel, text="Параметри Q-Learning",
                  font=("Arial", 12, "bold")).pack(pady=10)

        ttk.Label(left_panel, text="Alpha (Швидкість навчання):").pack(anchor=tk.W)
        self.alpha_var = tk.DoubleVar(value=0.3)
        ttk.Entry(left_panel, textvariable=self.alpha_var).pack(fill=tk.X, pady=2)

        ttk.Label(left_panel, text="Gamma (Дисконт):").pack(anchor=tk.W)
        self.gamma_var = tk.DoubleVar(value=0.95)
        ttk.Entry(left_panel, textvariable=self.gamma_var).pack(fill=tk.X, pady=2)

        ttk.Label(left_panel, text="Epsilon Decay (Згасання дослідження):").pack(anchor=tk.W)
        self.decay_var = tk.DoubleVar(value=0.995)
        ttk.Entry(left_panel, textvariable=self.decay_var).pack(fill=tk.X, pady=2)

        ttk.Label(left_panel, text="Кількість епізодів:").pack(anchor=tk.W, pady=(10, 0))
        self.episodes_var = tk.IntVar(value=500)
        ttk.Entry(left_panel, textvariable=self.episodes_var).pack(fill=tk.X, pady=2)

        self.btn_train = ttk.Button(left_panel, text="Запустити навчання",
                                    command=self.start_training)
        self.btn_train.pack(fill=tk.X, pady=10)

        self.btn_stop = ttk.Button(left_panel, text="Зупинити",
                                   command=self.stop_training, state=tk.DISABLED)
        self.btn_stop.pack(fill=tk.X, pady=5)

        self.btn_reset = ttk.Button(left_panel, text="Скинути (Очистити)",
                                    command=self.reset_all)
        self.btn_reset.pack(fill=tk.X, pady=5)

        self.status_var = tk.StringVar(value="Готовий до запуску.")
        ttk.Label(left_panel, textvariable=self.status_var,
                  wraplength=280, foreground="blue").pack(pady=20)

        stats_frame = ttk.LabelFrame(left_panel, text="Результати навчання")
        stats_frame.pack(fill=tk.X, pady=10)

        self.stat_time = tk.StringVar(value="Час навчання: -")
        self.stat_reward = tk.StringVar(value="Макс. винагорода: -")
        self.stat_steps = tk.StringVar(value="Мін. кроків: -")

        ttk.Label(stats_frame, textvariable=self.stat_time).pack(anchor=tk.W, pady=2)
        ttk.Label(stats_frame, textvariable=self.stat_reward).pack(anchor=tk.W, pady=2)
        ttk.Label(stats_frame, textvariable=self.stat_steps).pack(anchor=tk.W, pady=2)

        right_panel = ttk.Frame(self.root)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig, (self.ax_map, self.ax_reward, self.ax_steps) = \
            plt.subplots(1, 3, figsize=(12, 4))
        self.fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def draw_environment(self, current_pos=None):
        self.ax_map.clear()
        self.ax_map.set_title("Карта середовища")

        grid = np.zeros((self.grid_size, self.grid_size))
        for (x, y) in self.obstacles:
            grid[y, x] = 1
        grid[self.goal_pos[1], self.goal_pos[0]] = 3
        grid[self.start_pos[1], self.start_pos[0]] = 2
        if current_pos:
            grid[current_pos[1], current_pos[0]] = 4

        cmap = ListedColormap(['white', 'black', 'lightgreen', 'red', 'blue'])
        self.ax_map.imshow(grid, cmap=cmap, vmin=0, vmax=4)
        self.ax_map.set_xticks(np.arange(-.5, self.grid_size, 1), minor=True)
        self.ax_map.set_yticks(np.arange(-.5, self.grid_size, 1), minor=True)
        self.ax_map.grid(which="minor", color="gray", linestyle='-', linewidth=1)
        self.ax_map.tick_params(which="minor", size=0)
        self.ax_map.set_xticklabels([])
        self.ax_map.set_yticklabels([])
        self.canvas.draw_idle()

    def update_plots(self):
        self.ax_reward.clear()
        self.ax_reward.set_title("Накопичена винагорода")
        self.ax_reward.plot(self.rewards_history, color='green')
        self.ax_reward.set_xlabel("Епізод")

        self.ax_steps.clear()
        self.ax_steps.set_title("Кількість кроків до цілі")
        self.ax_steps.plot(self.steps_history, color='orange')
        self.ax_steps.set_xlabel("Епізод")

        self.canvas.draw_idle()

    def start_training(self):
        if self.is_training:
            return
        try:
            alpha = self.alpha_var.get()
            gamma = self.gamma_var.get()
            decay = self.decay_var.get()
            total_episodes = self.episodes_var.get()
        except ValueError:
            messagebox.showerror("Помилка", "Введіть коректні числові значення!")
            return

        self.agent = QLearningAgent(self.grid_size, self.grid_size,
                                    alpha=alpha, gamma=gamma, epsilon_decay=decay)
        self.is_training = True
        self.stop_flag = False
        self.btn_train.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)

        threading.Thread(target=self.training_loop,
                         args=(total_episodes,), daemon=True).start()

    def stop_training(self):
        self.stop_flag = True
        if self._anim_after_id is not None:
            self.root.after_cancel(self._anim_after_id)
            self._anim_after_id = None

    def reset_all(self):
        self.stop_training()
        self.is_training = False
        self.rewards_history.clear()
        self.steps_history.clear()
        self.agent = QLearningAgent(self.grid_size, self.grid_size)
        self.draw_environment()
        self.update_plots()
        self.status_var.set("Скинуто. Готовий до запуску.")
        self.stat_time.set("Час навчання: -")
        self.stat_reward.set("Макс. винагорода: -")
        self.stat_steps.set("Мін. кроків: -")
        self.btn_train.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)

    def training_loop(self, total_episodes):
        self.rewards_history = []
        self.steps_history = []
        start_time = time.time()

        for ep in range(total_episodes):
            if self.stop_flag:
                break

            state = self.env.reset()
            total_reward = 0
            steps = 0
            done = False

            while not done and steps < 200:
                action = self.agent.choose_action(state)
                next_state, reward, done = self.env.step(action)
                self.agent.learn(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                steps += 1

                if ep > total_episodes - 5 or ep % 50 == 0:
                    self.root.after(0, self.draw_environment, state)
                    time.sleep(0.03)

            self.agent.update_epsilon()
            self.rewards_history.append(total_reward)
            self.steps_history.append(steps)

            if ep % 10 == 0:
                self.root.after(0, self.update_plots)
                self.root.after(0, lambda e=ep: self.status_var.set(
                    f"Епізод: {e}/{total_episodes} | ε={self.agent.epsilon:.3f}"))

        self.training_duration = time.time() - start_time
        self.root.after(0, self.training_finished)

    def training_finished(self):
        self.is_training = False
        self.btn_train.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.update_plots()

        if self.rewards_history:
            self.stat_time.set(f"Час навчання: {self.training_duration:.2f} с")
            self.stat_reward.set(f"Макс. винагорода: {max(self.rewards_history):.1f}")
            self.stat_steps.set(f"Мін. кроків: {min(self.steps_history)}")

        # ВИПРАВЛЕННЯ: збираємо шлях через agent.get_best_path — без зміни env,
        # з детекцією петель
        path, reached_goal = self.agent.get_best_path(self.env)

        if reached_goal:
            self.status_var.set("Навчання завершено! Демонстрація оптимального шляху...")
        else:
            self.status_var.set("Навчання завершено. Агент не знайшов шлях — збільшіть епізоди або параметри.")

        self._animate_path(path, 0)

    def _animate_path(self, path, idx):
        if idx >= len(path):
            self.status_var.set("Оптимальний шлях показано.")
            return
        self.draw_environment(path[idx])
        self._anim_after_id = self.root.after(200, self._animate_path, path, idx + 1)


if __name__ == "__main__":
    root = tk.Tk()
    app = RobotNavApp(root)
    root.mainloop()