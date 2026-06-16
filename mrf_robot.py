"""
MRF-based Robot Perception and Navigation (CUDA Accelerated)
===========================================================
Implementacja Markov Random Field z akceleracją GPU (CuPy / CUDA)
za pomocą mechanizmu szachownicy (Red-Black Gibbs Sampling).

Wymagania: pip install cupy-cuda12x (lub odpowiednia wersja dla Twojego CUDA)
"""

import numpy as np
import cupy as cp  # Biblioteka CUDA zastępująca NumPy na GPU
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import heapq, time, os
from scipy.ndimage import binary_dilation


# ─────────────────────────────────────────────
#  1.  GENERATORY ŚRODOWISK (CPU - NumPy)
# ─────────────────────────────────────────────

class EnvironmentGenerator:
    """Generuje syntetyczne mapy z idealnie symetrycznymi i proporcjonalnymi ścianami."""

    @staticmethod
    def office_rooms(N: int = 40) -> np.ndarray:
        m = np.zeros((N, N), dtype=int)

        # Dynamiczna grubość ścian skalowana z rozmiarem N (ok. 2% rozmiaru mapy)
        thick = max(2, N // 50)

        # Ściany zewnętrzne
        m[0:thick, :] = m[-thick:, :] = m[:, 0:thick] = m[:, -thick:] = 1

        # Główne osie podziału pokojów
        c1, c2, mid = N // 3, 2 * N // 3, N // 2

        # Pionowe ściany pokojów
        for r in range(thick, mid):
            m[r, c1: c1 + thick] = 1
            m[r, c2: c2 + thick] = 1

        # Poziome ściany pokojów
        m[mid: mid + thick, thick:c1] = 1
        m[mid: mid + thick, c2 + thick: N - thick] = 1

        # Drzwi o stałej, proporcjonalnej szerokości
        door_w = max(4, N // 15)
        door_pos = mid // 2

        m[door_pos: door_pos + door_w, c1: c1 + thick] = 0
        m[door_pos: door_pos + door_w, c2: c2 + thick] = 0

        mid_door = c1 + (c2 - c1) // 2
        m[mid: mid + thick, mid_door: mid_door + door_w] = 0

        # Meble jako idealne, powtarzalne kwadraty
        f_size = max(4, N // 15)
        offset = thick + max(2, N // 30)

        furniture = [
            (offset, offset),
            (offset, N - f_size - offset),
            (c1 + thick + offset, offset),
            (c2 + thick + offset, offset),
            (offset, mid + thick + offset)
        ]
        for bx, by in furniture:
            if bx + f_size < N - thick and by + f_size < N - thick:
                m[by: by + f_size, bx: bx + f_size] = 1
        return m

    @staticmethod
    def warehouse(N: int = 40) -> np.ndarray:
        m = np.zeros((N, N), dtype=int)
        thick = max(2, N // 50)  # Skalowana grubość regału

        # Ściany zewnętrzne
        m[0:thick, :] = m[-thick:, :] = m[:, 0:thick] = m[:, -thick:] = 1

        # Matematycznie równe rozłożenie regałów (zawsze 5 sekcji regałów)
        available_width = N - 2 * thick
        step = available_width // 6

        for i in range(1, 6):
            sc = thick + i * step - (thick // 2)

            # Korytarz poprzeczny dokładnie na środku magazynu
            gap_start = N // 3
            gap_len = max(6, N // 8)
            gap_end = gap_start + gap_len

            # Generowanie idealnie równych segmentów regałów
            m[thick: gap_start, sc: sc + thick] = 1
            m[gap_end: N - thick, sc: sc + thick] = 1
        return m

    @staticmethod
    def maze(N: int = 35) -> np.ndarray:
        # Zaczynamy od pełnej matrycy ścian
        m = np.ones((N, N), dtype=int)

        # W labiryncie idealną powtarzalność uzyskamy, gdy ścieżka i ściana są TEJ SAMEJ grubości
        thick = max(2, N // 45)
        if thick % 2 == 0: thick += 1  # Wygodniej operować na nieparzystych modułach

        # Ściany zewnętrzne
        m[0:thick, :] = m[-thick:, :] = m[:, 0:thick] = m[:, -thick:] = 1

        # Obliczanie równej siatki komórek
        step = 2 * thick
        cols = (N - 2 * thick) // step

        visited = np.zeros((cols, cols), dtype=bool)

        def carve(cx, cy):
            visited[cy, cx] = True
            # Wyznacz współrzędne komórki (korytarza)
            rx = thick + cx * step
            ry = thick + cy * step
            m[ry: ry + thick, rx: rx + thick] = 0

            dirs = [(0, -1), (0, 1), (-1, 0), (1, 0)]
            np.random.shuffle(dirs)

            for dcx, dcy in dirs:
                ncx, ncy = cx + dcx, cy + dcy
                if 0 <= ncx < cols and 0 <= ncy < cols and not visited[ncy, ncx]:
                    # Usuwanie ściany dzielącej – powstaje korytarz o identycznej długości i grubości
                    if dcx == 1:
                        m[ry: ry + thick, rx + thick: rx + step] = 0
                    elif dcx == -1:
                        m[ry: ry + thick, rx - thick: rx] = 0
                    elif dcy == 1:
                        m[ry + thick: ry + step, rx: rx + thick] = 0
                    elif dcy == -1:
                        m[ry - thick: ry, rx: rx + thick] = 0
                    carve(ncx, ncy)

        if cols > 0:
            carve(0, 0)

        # Gwarancja czystego startu i mety w rogach labiryntu
        m[thick: 2 * thick, thick: 2 * thick] = 0
        m[N - 2 * thick: N - thick, N - 2 * thick: N - thick] = 0
        return m


# ─────────────────────────────────────────────
#  2.  MODEL SENSOROWY LIDARU (CPU - NumPy)
# ─────────────────────────────────────────────

class LidarSensor:
    """Symuluje zaszumianie danych na CPU."""
    def __init__(self, noise_rate: float = 0.20, missing_rate: float = 0.04):
        self.noise_rate = noise_rate
        self.missing_rate = missing_rate

    def scan(self, true_map: np.ndarray) -> np.ndarray:
        N = true_map.shape[0]
        noisy = true_map.copy().astype(float)
        flip = np.random.random((N, N)) < self.noise_rate
        noisy[flip] = 1 - noisy[flip]
        unknown = np.random.random((N, N)) < self.missing_rate
        noisy[unknown] = -1.0
        return noisy


# ─────────────────────────────────────────────
#  3.  MARKOV RANDOM FIELD (GPU - CuPy Accelerated)
# ─────────────────────────────────────────────

class OccupancyMRF:
    """
    Zrównoleglony model MRF za pomocą CuPy na GPU Nvidia CUDA.
    Używa techniki szachownicy do jednoczesnego próbkowania niezależnych pikseli.
    """
    def __init__(self, sensor: LidarSensor, beta: float = 0.1, prior_occ: float = 0.3):
        self.sensor = sensor
        self.beta = beta
        # Alokacja stałych prawdopodobieństw bezpośrednio na GPU
        self.log_prior = cp.array([np.log(1 - prior_occ), np.log(prior_occ)], dtype=cp.float32)
        self.eps = float(np.clip(sensor.noise_rate, 1e-9, 1 - 1e-9))

        self.energy_history = []
        self.accuracy_history = []
        self.temp_history = []

    def global_energy(self, x: cp.ndarray, obs: cp.ndarray) -> float:
        """W pełni wektorowe obliczanie energii globalnej na GPU."""
        # Data term
        e_data_0 = cp.where(obs == 0, -cp.log(1.0 - self.eps), cp.where(obs == 1, -cp.log(self.eps), 0.0))
        e_data_1 = cp.where(obs == 1, -cp.log(1.0 - self.eps), cp.where(obs == 0, -cp.log(self.eps), 0.0))

        data_term = cp.where(x == 1, e_data_1, e_data_0).sum()
        prior_term = cp.where(x == 1, -self.log_prior[1], -self.log_prior[0]).sum()

        # Potencjały sąsiedztwa (klik poziome i pionowe)
        h_cliques = self.beta * (x[:, :-1] != x[:, 1:]).sum()
        v_cliques = self.beta * (x[:-1, :] != x[1:, :]).sum()

        return float(data_term + prior_term + h_cliques + v_cliques)

    def gibbs_sweep_cuda(self, x: cp.ndarray, obs: cp.ndarray, T: float,
                           red_mask: cp.ndarray, black_mask: cp.ndarray,
                           e_data_0: cp.ndarray, e_data_1: cp.ndarray) -> cp.ndarray:
        """
        Zrównoleglone próbkowanie Gibbsa. Wykonuje tylko 2 iteracje zamiast N^2.
        """
        T_eff = max(T, 1e-8)
        e_prior_0 = -self.log_prior[0]
        e_prior_1 = -self.log_prior[1]

        # Aktualizujemy najpierw czerwone komórki, potem czarne
        for mask in (red_mask, black_mask):
            # 1. Oblicz energię lokalną dla stanu x_i = 0 (zliczamy ilu sąsiadów to 1)
            padded_1 = cp.pad(x, 1, mode='constant', constant_values=0)
            clique_0 = self.beta * (
                (padded_1[:-2, 1:-1] == 1) + (padded_1[2:, 1:-1] == 1) +
                (padded_1[1:-1, :-2] == 1) + (padded_1[1:-1, 2:] == 1)
            )
            e0 = e_data_0 + e_prior_0 + clique_0

            # 2. Oblicz energię lokalną dla stanu x_i = 1 (zliczamy ilu sąsiadów to 0)
            padded_0 = cp.pad(x, 1, mode='constant', constant_values=1)
            clique_1 = self.beta * (
                (padded_0[:-2, 1:-1] == 0) + (padded_0[2:, 1:-1] == 0) +
                (padded_0[1:-1, :-2] == 0) + (padded_0[1:-1, 2:] == 0)
            )
            e1 = e_data_1 + e_prior_1 + clique_1

            # 3. Prawdopodobieństwo warunkowe Boltzmanna (Sigmoid)
            delta = (e1 - e0) / T_eff
            delta_c = cp.clip(delta, -40, 40)
            p1 = 1.0 / (1.0 + cp.exp(delta_c))

            # 4. Losowanie wartości i aplikacja maski szachownicy
            rand_vals = cp.random.random(x.shape, dtype=cp.float32)
            new_vals = cp.where(rand_vals < p1, 1, 0)
            x = cp.where(mask, new_vals, x)

        return x

    def run(self, true_map: np.ndarray, obs: np.ndarray, T_start: float = 3.0,
            T_min: float = 0.05, n_sweeps: int = 120, callback = None) -> np.ndarray:
        """Główna pętla Simulated Annealing wykonująca się na karcie GPU."""
        N = true_map.shape[0]

        # Przenoszenie danych wejściowych z RAM (CPU) do VRAM (GPU)
        true_map_gpu = cp.asarray(true_map, dtype=cp.int32)
        obs_gpu = cp.asarray(obs, dtype=cp.float32)

        # Inicjalizacja stanu mapy na GPU
        x = cp.where(obs_gpu < 0,
                     cp.random.randint(0, 2, (N, N), dtype=cp.int32),
                     cp.clip(obs_gpu, 0, 1).astype(cp.int32))

        # Przygotowanie masek szachownicy (Red-Black) na GPU
        r_idx, c_idx = cp.indices((N, N))
        red_mask = (r_idx + c_idx) % 2 == 0
        black_mask = ~red_mask

        # Prekomputacja stałych komponentów danych na GPU (przyspiesza pętlę)
        e_data_0 = cp.where(obs_gpu == 0, -cp.log(1.0 - self.eps), cp.where(obs_gpu == 1, -cp.log(self.eps), 0.0))
        e_data_1 = cp.where(obs_gpu == 1, -cp.log(1.0 - self.eps), cp.where(obs_gpu == 0, -cp.log(self.eps), 0.0))

        self.energy_history.clear()
        self.accuracy_history.clear()
        self.temp_history.clear()

        for k in range(n_sweeps):
            T = T_start * (T_min / T_start) ** (k / max(n_sweeps - 1, 1))

            # Wywołanie zoptymalizowanego kroku Gibbsa
            x = self.gibbs_sweep_cuda(x, obs_gpu, T, red_mask, black_mask, e_data_0, e_data_1)

            # Obliczanie metryk (również bezpośrednio na GPU)
            e = self.global_energy(x, obs_gpu)
            acc = float(cp.mean(x == true_map_gpu))

            self.energy_history.append(e)
            self.accuracy_history.append(acc)
            self.temp_history.append(T)

            if callback and (k % 10 == 0 or k == n_sweeps - 1):
                # .get() pobiera tablicę z GPU z powrotem do NumPy na potrzeby wizualizacji
                callback(x.get(), k + 1, T, acc)

        return x.get()  # Zwracamy wynik do pamięci CPU


# ─────────────────────────────────────────────
#  4.  PLANOWANIE RUCHU: A* (CPU - NumPy)
# ─────────────────────────────────────────────

class AStarPlanner:
    """Planowanie ścieżki realizowane na CPU."""
    def __init__(self, safety_margin: int = 1):
        self.safety_margin = safety_margin

    def _inflated_map(self, grid: np.ndarray) -> np.ndarray:
        if self.safety_margin == 0: return grid
        struct = np.ones((2 * self.safety_margin + 1,) * 2)
        return binary_dilation(grid, structure=struct).astype(int)

    @staticmethod
    def _heuristic(a, b):
        return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    def find_free_cell(self, grid: np.ndarray, preferred, inflated=None) -> tuple:
        if inflated is None: inflated = self._inflated_map(grid)
        r, c = preferred
        N = grid.shape[0]
        for d in range(N):
            for dr in range(-d, d + 1):
                for dc in range(-d, d + 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < N and 0 <= nc < N and inflated[nr, nc] == 0:
                        return (nr, nc)
        return None

    def plan(self, grid: np.ndarray, start, goal) -> list | None:
        inflated = self._inflated_map(grid)
        if inflated[start[0], start[1]] == 1: start = self.find_free_cell(grid, start, inflated)
        if inflated[goal[0], goal[1]] == 1: goal = self.find_free_cell(grid, goal, inflated)
        if start is None or goal is None: return None

        open_heap = []
        heapq.heappush(open_heap, (0.0, start))
        came_from = {start: None}
        g_score = {start: 0.0}

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal:
                path = []
                while current:
                    path.append(current)
                    current = came_from[current]
                return path[::-1]

            for dr, dc in ((-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)):
                nr, nc = current[0] + dr, current[1] + dc
                if not (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]): continue
                if inflated[nr, nc] == 1: continue
                step = 1.414 if (dr and dc) else 1.0
                tg = g_score[current] + step
                neighbor = (nr, nc)
                if neighbor not in g_score or tg < g_score[neighbor]:
                    g_score[neighbor] = tg
                    f = tg + self._heuristic(neighbor, goal)
                    heapq.heappush(open_heap, (f, neighbor))
                    came_from[neighbor] = current
        return None


# ─────────────────────────────────────────────
#  5.  WIZUALIZACJA (CPU)
# ─────────────────────────────────────────────

class Visualizer:
    FREE_C, OCC_C, UNK_C = np.array([220, 218, 190])/255, np.array([30, 30, 26])/255, np.array([136, 135, 128])/255
    ROBOT_C, PATH_C, GOAL_C = "#E85D24", "#378ADD", "#1D9E75"

    @classmethod
    def _draw_map(cls, ax, grid, title, path=None, start=None, goal=None, obs=None):
        N = grid.shape[0]
        rgb = np.zeros((N, N, 3))
        for r in range(N):
            for c in range(N):
                if obs is not None and obs[r, c] < 0: rgb[r, c] = cls.UNK_C
                elif grid[r, c] == 1: rgb[r, c] = cls.OCC_C
                else: rgb[r, c] = cls.FREE_C
        ax.imshow(rgb, interpolation="nearest")
        if path and len(path) > 1:
            ax.plot([p[1] for p in path], [p[0] for p in path], color=cls.PATH_C, linewidth=1.8, zorder=3)
        if start: ax.scatter(start[1], start[0], c=cls.ROBOT_C, s=90, zorder=5, edgecolors="white")
        if goal: ax.scatter(goal[1], goal[0], c=cls.GOAL_C, s=110, zorder=5, marker="*", edgecolors="white")
        ax.set_title(title, fontsize=10, pad=5)
        ax.axis("off")

    @classmethod
    def main_figure(cls, true_map, obs_map, recon_map, energy_hist, acc_hist, temp_hist,
                    path_true=None, path_recon=None, start=None, goal=None, noise_rate=None, beta=None,
                    save_path="results/mrf_result.png"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig = plt.figure(figsize=(17, 10), facecolor="#f8f7f4")
        gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.40, wspace=0.25, left=0.04, right=0.98, top=0.91, bottom=0.06)

        ax_true, ax_noisy, ax_recon, ax_diff = fig.add_subplot(gs[0:2, 0]), fig.add_subplot(gs[0:2, 1]), fig.add_subplot(gs[0:2, 2]), fig.add_subplot(gs[0:2, 3])
        ax_e, ax_acc, ax_temp = fig.add_subplot(gs[2, 0:2]), fig.add_subplot(gs[2, 2]), fig.add_subplot(gs[2, 3])

        cls._draw_map(ax_true, true_map, "Prawdziwa mapa (ground truth)", path=path_true, start=start, goal=goal)
        cls._draw_map(ax_noisy, (obs_map > 0).astype(int), f"Obserwacja lidaru (ε={noise_rate:.0%})", obs=obs_map)
        cls._draw_map(ax_recon, recon_map, f"Rekonstrukcja MRF (CUDA) · β={beta}", path=path_recon, start=start, goal=goal)

        N = true_map.shape[0]
        diff_rgb = np.zeros((N, N, 3)); diff_rgb[true_map == 1] = cls.OCC_C
        diff = recon_map != true_map
        diff_rgb[(diff) & (recon_map == 1)] = np.array([220, 80, 50]) / 255
        diff_rgb[(diff) & (recon_map == 0)] = np.array([55, 138, 221]) / 255
        ax_diff.imshow(diff_rgb, interpolation="nearest")
        ax_diff.set_title("Błędy rekonstrukcji", fontsize=10, pad=5); ax_diff.axis("off")
        ax_diff.legend(handles=[mpatches.Patch(color=[220/255,80/255,50/255], label="FP"), mpatches.Patch(color=[55/255,138/255,221/255], label="FN")], fontsize=7.5, loc="lower right")

        iters = range(1, len(energy_hist) + 1)
        ax_e.plot(iters, energy_hist, color="#378ADD"); ax_e.set_title("Energia globalna U(x)"); ax_e.grid(True)
        ax_acc.plot(iters, [a * 100 for a in acc_hist], color="#1D9E75"); ax_acc.set_title("Dokładność %"); ax_acc.grid(True); ax_acc.set_ylim(50, 101)
        ax_temp.semilogy(iters, temp_hist, color="#E85D24"); ax_temp.set_title("Temperatura T"); ax_temp.grid(True)

        fig.suptitle(f"MRF Robot Perception (CUDA) · Dokładność końcowa: {acc_hist[-1]*100:.1f}%", fontsize=13, fontweight="bold", y=0.97)
        plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"[Wizualizacja] Zapisano: {save_path}")

    @classmethod
    def animation_frames(cls, frames, true_map, obs_map, start=None, goal=None, save_dir="results/frames"):
        os.makedirs(save_dir, exist_ok=True)
        for i, (grid, sweep, T, acc) in enumerate(frames):
            fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor="#f8f7f4")
            cls._draw_map(axes[0], true_map, "Ground truth", start=start, goal=goal)
            cls._draw_map(axes[1], (obs_map > 0).astype(int), "Lidar (zaszumiony)", obs=obs_map)
            cls._draw_map(axes[2], grid, f"MRF  sweep={sweep}  T={T:.3f}  acc={acc*100:.1f}%", start=start, goal=goal)
            plt.tight_layout(); plt.savefig(f"{save_dir}/frame_{i:03d}.png", dpi=100, bbox_inches="tight"); plt.close(fig)
        print(f"[Animacja] Zapisanego klatki w {save_dir}/")


# ─────────────────────────────────────────────
#  6.  GŁÓWNY EKSPERYMENT
# ─────────────────────────────────────────────

def run_experiment(env_type="office", N=150, noise_rate=0.22, beta=1.8, T_start=3.0, n_sweeps=150, seed=42):
    np.random.seed(seed)
    cp.random.seed(seed) # Ustawienie seeda również dla losowań GPU

    print("=" * 60)
    print(f"MRF Robot Perception [AKCELERACJA CUDA GPU]")
    print(f"  Środowisko={env_type}  Rozmiar={N}x{N}  ε={noise_rate}  β={beta}  Sweeps={n_sweeps}")
    print("=" * 60)

    gen = EnvironmentGenerator()
    if env_type == "office": true_map = gen.office_rooms(N)
    elif env_type == "warehouse": true_map = gen.warehouse(N)
    else: true_map = gen.maze(N)

    sensor = LidarSensor(noise_rate=noise_rate, missing_rate=0.04)
    obs = sensor.scan(true_map)
    naive = np.where(obs < 0, 0, obs.clip(0)).astype(int)
    naive_acc = np.mean(naive == true_map) * 100
    print(f"[1] Generowanie zakończone. Naiwna dokładność: {naive_acc:.1f}%")

    mrf = OccupancyMRF(sensor, beta=beta)
    frames = []

    def cb(g, sw, T, acc):
        frames.append((g, sw, T, acc))
        print(f"  Sweep {sw:3d}/{n_sweeps} | T={T:.4f} | Dokładność: {acc * 100:.1f}%")

    print(f"[2] Uruchamianie równoległego Gibbs + SA na GPU...")
    t0 = time.time()
    recon_map = mrf.run(true_map, obs, T_start=T_start, T_min=0.0001, n_sweeps=n_sweeps, callback=cb)
    dt = time.time() - t0

    final_acc = np.mean(recon_map == true_map) * 100
    print(f"--> Koniec MRF. Czas wykonania na GPU: {dt:.3f} sekund! Dokładność: {final_acc:.1f}%")

    print("[3] Planowanie trasy A* na CPU...")
    planner = AStarPlanner(safety_margin=1)
    start, goal = (2, 2), (2, N - 3)
    path_true = planner.plan(true_map, start, goal)
    path_recon = planner.plan(recon_map, start, goal)

    print("[4] Generowanie wykresów wynikowych...")
    Visualizer.main_figure(true_map, obs, recon_map, mrf.energy_history, mrf.accuracy_history, mrf.temp_history,
                           path_true=path_true, path_recon=path_recon, start=start, goal=goal, noise_rate=noise_rate, beta=beta,
                           save_path=f"results/mrf_{env_type}_cuda_result.png")

    # Renderujemy tylko co drugą klatkę animacji, by nie obciążać dysku CPU
    Visualizer.animation_frames(frames[::2], true_map, obs, start=start, goal=goal, save_dir=f"results/frames_{env_type}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    # Skalowanie eksperymentu do dużej mapy 150x150, która na CPU trwałaby bardzo długo
    run_experiment(
        env_type="office",
        N=900,
        noise_rate=0.01,
        beta=7.1,
        T_start=3.0,
        n_sweeps=100
    )
    run_experiment(
        env_type="warehouse",
        N=900,
        noise_rate=0.01,
        beta=7.1,
        T_start=3.0,
        n_sweeps=100
    )
    # run_experiment(
    #     env_type="maze",
    #     N=900,
    #     noise_rate=0.1,
    #     beta=1.1,
    #     T_start=3.0,
    #     n_sweeps=100
    # )
    run_experiment(
        env_type="maze",
        N=900,
        noise_rate=0.15,
        beta=7.1,
        T_start=3.0,
        n_sweeps=260
    )

    print("\n✓ Wszystkie skompilowane wyniki i animacje zapisano w katalogu results/")