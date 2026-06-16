from pathlib import Path
import argparse
import time
import numpy as np
from PIL import Image

try:
    import cupy as cp
    print("Jest CUDA")
except Exception as e:
    cp = None
    _cupy_import_error = e
    print("Nie ma CUDA")


# ─────────────────────────────────────────────────────────────────────────────
#  Wersja CUDA – jeden kanał (bez zmian w stosunku do oryginału)
# ─────────────────────────────────────────────────────────────────────────────

class StochasticRelaxationCUDA:
    def __init__(self, observed, n_levels=8, beta=1.2, sigma=15.0, neighborhood=4):
        if cp is None:
            raise ImportError(f"CuPy nie jest dostępne: {_cupy_import_error}")
        self.g = cp.asarray(observed.astype(np.float32))
        self.H, self.W = observed.shape
        self.L = int(n_levels)
        self.beta = float(beta)
        self.sigma = float(sigma)
        self.neighborhood = int(neighborhood)
        self.level_values = cp.linspace(0, 255, self.L, dtype=cp.float32)
        self.x = self._quantize(self.g)

    def _quantize(self, img):
        diffs = cp.abs(img[..., None] - self.level_values[None, None, :])
        return cp.argmin(diffs, axis=-1).astype(cp.int32)

    def neighbor_mismatch_counts(self, label):
        x = self.x
        mism = cp.zeros_like(x, dtype=cp.float32)
        shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if self.neighborhood == 8:
            shifts += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        for di, dj in shifts:
            rolled = cp.roll(x, shift=(di, dj), axis=(0, 1))
            valid = cp.ones((self.H, self.W), dtype=cp.float32)
            if di == -1: valid[-1, :] = 0
            elif di == 1: valid[0, :] = 0
            if dj == -1: valid[:, -1] = 0
            elif dj == 1: valid[:, 0] = 0
            mism += valid * (rolled != label)
        return mism

    def sweep_checkerboard(self, T):
        ii, jj = cp.indices((self.H, self.W))
        for parity in (0, 1):
            mask = ((ii + jj) % 2 == parity)
            energies = []
            for l in range(self.L):
                mu = self.level_values[l]
                data_e = ((self.g - mu) ** 2) / (2.0 * self.sigma ** 2)
                smooth_e = self.beta * self.neighbor_mismatch_counts(l)
                energies.append(data_e + smooth_e)
            E = cp.stack(energies, axis=-1)
            logp = -E / T
            logp = logp - cp.max(logp, axis=-1, keepdims=True)
            p = cp.exp(logp)
            p = p / cp.sum(p, axis=-1, keepdims=True)
            u = cp.random.random((self.H, self.W), dtype=cp.float32)
            cdf = cp.cumsum(p, axis=-1)
            new_labels = cp.argmax((u[..., None] <= cdf), axis=-1).astype(cp.int32)
            self.x = cp.where(mask, new_labels, self.x)

    def total_energy(self):
        mu = self.level_values[self.x]
        data_term = cp.sum(((self.g - mu) ** 2) / (2.0 * self.sigma ** 2))
        pair_term = 0.0
        pair_term += cp.sum(self.x[:, :-1] != self.x[:, 1:])
        pair_term += cp.sum(self.x[:-1, :] != self.x[1:, :])
        if self.neighborhood == 8:
            pair_term += cp.sum(self.x[:-1, :-1] != self.x[1:, 1:])
            pair_term += cp.sum(self.x[:-1, 1:] != self.x[1:, :-1])
        return float((data_term + self.beta * pair_term).get())

    def reconstruction(self):
        arr = self.level_values[self.x]
        return cp.asnumpy(cp.clip(arr, 0, 255).astype(cp.uint8))

    def run(self, n_sweeps=40, C=3.0, Tmin=0.3, seed=42):
        cp.random.seed(seed)
        energies = []
        for k in range(1, n_sweeps + 1):
            T = max(C / np.log(1 + k), Tmin)
            self.sweep_checkerboard(T)
            energies.append(self.total_energy())
        return self.reconstruction(), np.array(energies, dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
#  Wersja CPU – jeden kanał (bez zmian)
# ─────────────────────────────────────────────────────────────────────────────

class StochasticRelaxationCPU:
    def __init__(self, observed, n_levels=8, beta=1.2, sigma=15.0, neighborhood=4):
        self.g = observed.astype(float)
        self.H, self.W = observed.shape
        self.L = int(n_levels)
        self.beta = float(beta)
        self.sigma = float(sigma)
        self.neighborhood = int(neighborhood)
        self.level_values = np.linspace(0, 255, self.L)
        self.x = self._quantize(self.g)

    def _quantize(self, img):
        idx = np.abs(img[..., None] - self.level_values[None, None, :]).argmin(axis=-1)
        return idx.astype(np.int32)

    def _neighbors(self, i, j):
        dirs4  = [(-1,0),(1,0),(0,-1),(0,1)]
        dirs8  = dirs4 + [(-1,-1),(-1,1),(1,-1),(1,1)]
        dirs12 = dirs8 + [(-2,0),(0,2),(0,-2),(2,0)]
        if self.neighborhood == 4:   dirs = dirs4
        elif self.neighborhood == 8: dirs = dirs8
        else:                        dirs = dirs12
        return [(i+di, j+dj) for di,dj in dirs
                if 0 <= i+di < self.H and 0 <= j+dj < self.W]

    def local_energy(self, i, j, label):
        mu_l = self.level_values[label]
        e = ((self.g[i,j] - mu_l)**2) / (2*self.sigma**2)
        for ni,nj in self._neighbors(i,j):
            e += self.beta * (label != self.x[ni,nj])
        return e

    def gibbs_update_site(self, i, j, T):
        energies = np.array([self.local_energy(i,j,l) for l in range(self.L)])
        logp = -energies / T
        logp -= logp.max()
        p = np.exp(logp); p /= p.sum()
        self.x[i,j] = np.random.choice(self.L, p=p)

    def sweep(self, T):
        coords = [(i,j) for i in range(self.H) for j in range(self.W)]
        np.random.shuffle(coords)
        for i,j in coords:
            self.gibbs_update_site(i, j, T)

    def total_energy(self):
        e = 0.0
        for i in range(self.H):
            for j in range(self.W):
                mu_l = self.level_values[self.x[i,j]]
                e += ((self.g[i,j] - mu_l)**2) / (2*self.sigma**2)
        e += self.beta * np.sum(self.x[:,:-1] != self.x[:,1:])
        e += self.beta * np.sum(self.x[:-1,:] != self.x[1:,:])
        if self.neighborhood == 8:
            e += self.beta * np.sum(self.x[:-1,:-1] != self.x[1:,1:])
            e += self.beta * np.sum(self.x[:-1,1:]  != self.x[1:,:-1])
        return float(e)

    def reconstruction(self):
        return np.clip(self.level_values[self.x], 0, 255).astype(np.uint8)

    def run(self, n_sweeps=40, C=3.0, Tmin=0.3, seed=42):
        np.random.seed(seed)
        energies = []
        for k in range(1, n_sweeps + 1):
            T = max(C / np.log(1+k), Tmin)
            self.sweep(T)
            energies.append(self.total_energy())
        return self.reconstruction(), np.array(energies, dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
#  NOWE: Wersja kolorowa – trzy strategie przetwarzania RGB
# ─────────────────────────────────────────────────────────────────────────────

class ColorRestorationMode:
    """Trzy sposoby obsługi koloru."""
    INDEPENDENT = "independent"  # R, G, B osobno – najszybszy, może dawać artefakty barwne
    LUMINANCE   = "luminance"    # tylko jasność (Y z YCbCr), Cb/Cr przepuszczone bez zmian
    JOINT       = "joint"        # wspólny prior międzykanałowy – najlepsza jakość


class ColorStochasticRelaxation:
    """
    Odszumianie kolorowych obrazów RGB metodą Geman & Geman.

    Trzy tryby (--color-mode):
      independent  Każdy kanał (R,G,B) traktowany oddzielnie.
                   Szybkie, ale może wystąpić lekkie rozmycie barw na krawędziach.

      luminance    Konwersja do YCbCr. Odszumiany jest tylko kanał Y (jasność).
                   Kanały Cb, Cr (barwa) pozostają bez zmian.
                   Dobry tryb gdy szum jest głównie luminancyjny (np. JPEG, ISO).

      joint        Jeden wspólny Gibbs Sampler na trzy kanały naraz.
                   Prior karze za różnicę we WSZYSTKICH kanałach między sąsiadami
                   → krawędzie z jednego kanału pomagają w pozostałych.
                   Najlepsza jakość, ~3× wolniej niż independent.
    """

    def __init__(self, observed_rgb: np.ndarray,
                 n_levels: int = 16,
                 beta: float = 20.0,
                 sigma: float = 30.0,
                 neighborhood: int = 4,
                 mode: str = ColorRestorationMode.LUMINANCE,
                 use_cuda: bool = True):
        assert observed_rgb.ndim == 3 and observed_rgb.shape[2] == 3, \
            "Oczekiwany obraz RGB (H×W×3)"
        self.rgb = observed_rgb.astype(np.float32)
        self.H, self.W = observed_rgb.shape[:2]
        self.n_levels  = n_levels
        self.beta      = beta
        self.sigma     = sigma
        self.neighborhood = neighborhood
        self.mode      = mode
        self.use_cuda  = use_cuda and (cp is not None)

    def _make_restorer(self, channel_arr: np.ndarray, seed_offset: int = 0):
        """Tworzy właściwy obiekt restoratora (CUDA lub CPU) dla jednego kanału."""
        if self.use_cuda:
            return StochasticRelaxationCUDA(
                channel_arr, self.n_levels, self.beta,
                self.sigma, self.neighborhood)
        return StochasticRelaxationCPU(
            channel_arr, self.n_levels, self.beta,
            self.sigma, self.neighborhood)

    # ── tryb INDEPENDENT ────────────────────────────────────────────────────

    def _run_independent(self, n_sweeps, C, Tmin, seed) -> tuple:
        """Przetwarza R, G, B jako trzy niezależne obrazy szare."""
        result = np.zeros_like(self.rgb, dtype=np.uint8)
        all_energies = []
        channel_names = ["R", "G", "B"]

        for ch in range(3):
            print(f"  Kanał {channel_names[ch]}...")
            r = self._make_restorer(self.rgb[:, :, ch])
            restored, energies = r.run(n_sweeps, C, Tmin, seed + ch)
            result[:, :, ch] = restored
            all_energies.append(energies)

        # Łączna energia = suma kanałów
        return result, np.array(all_energies).sum(axis=0)

    # ── tryb LUMINANCE ───────────────────────────────────────────────────────

    def _run_luminance(self, n_sweeps, C, Tmin, seed) -> tuple:
        """
        Konwertuje do YCbCr, odszumia tylko Y, rekonstruuje RGB.
        Zachowuje barwy oryginału – idealny dla szumu ISO/JPEG.
        """
        img_pil  = Image.fromarray(self.rgb.astype(np.uint8), "RGB")
        img_ycbcr = img_pil.convert("YCbCr")
        ycbcr = np.array(img_ycbcr, dtype=np.float32)

        Y, Cb, Cr = ycbcr[:,:,0], ycbcr[:,:,1], ycbcr[:,:,2]

        print("  Kanał Y (jasność)...")
        r = self._make_restorer(Y)
        Y_restored, energies = r.run(n_sweeps, C, Tmin, seed)

        ycbcr_out = np.stack([Y_restored.astype(np.float32),
                              Cb, Cr], axis=2)
        ycbcr_out = np.clip(ycbcr_out, 0, 255).astype(np.uint8)
        result_pil = Image.fromarray(ycbcr_out, "YCbCr").convert("RGB")
        return np.array(result_pil, dtype=np.uint8), energies

    # ── tryb JOINT ───────────────────────────────────────────────────────────

    def _run_joint(self, n_sweeps, C, Tmin, seed) -> tuple:
        """
        Wspólny Gibbs Sampler na R, G, B jednocześnie.
        Prior: piksel (i,j) i sąsiad (ni,nj) są 'zgodne' jeśli wszystkie
        trzy kanały mają tę samą etykietę → sygnał krawędzi z jednego kanału
        pomaga sąsiednim.

        Energia lokalna dla kanału c w pikselu (i,j) z etykietą l:
            E_c(l) = (g_c[i,j] - μ_l)² / 2σ²
                   + β · Σ_{sąsiedzi r} 𝟙[l ≠ x_c[r]]  ← klasyczny prior

        Człon wiążący kanały (cross-channel):
            E_cross(l) = β_cross · Σ_{sąsiedzi r} Σ_{c'≠c} 𝟙[l ≠ x_c'[r]]
        """
        level_values = np.linspace(0, 255, self.n_levels)

        # argmin zwraca indeksy w osi 2 z shape (H,W,L)
        xR = np.argmin(np.abs(self.rgb[:, :, 0:1] - level_values), axis=2).astype(np.int32)
        xG = np.argmin(np.abs(self.rgb[:, :, 1:2] - level_values), axis=2).astype(np.int32)
        xB = np.argmin(np.abs(self.rgb[:, :, 2:3] - level_values), axis=2).astype(np.int32)

        labels = [xR, xG, xB]
        beta_cross = self.beta * 0.3   # siła wiązania między kanałami

        dirs4  = [(-1,0),(1,0),(0,-1),(0,1)]
        dirs8  = dirs4 + [(-1,-1),(-1,1),(1,-1),(1,1)]
        dirs   = dirs8 if self.neighborhood == 8 else dirs4

        np.random.seed(seed)
        energies = []
        H, W, L = self.H, self.W, self.n_levels

        for k in range(1, n_sweeps + 1):
            T = max(C / np.log(1 + k), Tmin)

            for ch in range(3):
                g_ch = self.rgb[:, :, ch]
                x_ch = labels[ch]
                other_channels = [labels[c] for c in range(3) if c != ch]

                # Raster scan
                coords = [(i,j) for i in range(H) for j in range(W)]
                np.random.shuffle(coords)

                for i, j in coords:
                    log_probs = np.zeros(L)
                    for l in range(L):
                        mu_l = level_values[l]
                        # Człon danych
                        e = (g_ch[i,j] - mu_l)**2 / (2*self.sigma**2)
                        # Prior wewnątrz kanału
                        for di,dj in dirs:
                            ni,nj = i+di, j+dj
                            if 0 <= ni < H and 0 <= nj < W:
                                e += self.beta * (l != x_ch[ni,nj])
                        # Prior między kanałami
                        for x_other in other_channels:
                            for di,dj in dirs:
                                ni,nj = i+di, j+dj
                                if 0 <= ni < H and 0 <= nj < W:
                                    e += beta_cross * (l != x_other[ni,nj])
                        log_probs[l] = -e / T

                    log_probs -= log_probs.max()
                    p = np.exp(log_probs); p /= p.sum()
                    x_ch[i,j] = np.random.choice(L, p=p)

            # Energia
            e_total = 0.0
            for ch in range(3):
                mu = level_values[labels[ch]]
                e_total += np.sum((self.rgb[:,:,ch] - mu)**2) / (2*self.sigma**2)
            e_total += self.beta * sum(
                np.sum(labels[c][:,:-1] != labels[c][:,1:]) +
                np.sum(labels[c][:-1,:] != labels[c][1:,:])
                for c in range(3))
            energies.append(e_total)

            pct = k / n_sweeps * 100
            bar = "█"*(k*20//n_sweeps) + "░"*(20 - k*20//n_sweeps)
            print(f"\r  [{bar}] {pct:5.1f}%  sweep {k}/{n_sweeps}  T={T:.3f}",
                  end="", flush=True)

        print()
        result = np.stack(
            [np.clip(level_values[labels[c]], 0, 255).astype(np.uint8)
             for c in range(3)], axis=2)
        return result, np.array(energies)

    # ── główna metoda ────────────────────────────────────────────────────────

    def run(self, n_sweeps=40, C=3.0, Tmin=0.3, seed=42) -> tuple:
        print(f"\n  Tryb koloru: {self.mode}")
        if self.mode == ColorRestorationMode.INDEPENDENT:
            return self._run_independent(n_sweeps, C, Tmin, seed)
        elif self.mode == ColorRestorationMode.LUMINANCE:
            return self._run_luminance(n_sweeps, C, Tmin, seed)
        elif self.mode == ColorRestorationMode.JOINT:
            return self._run_joint(n_sweeps, C, Tmin, seed)
        else:
            raise ValueError(f"Nieznany tryb: {self.mode}")


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers wejście/wyjście
# ─────────────────────────────────────────────────────────────────────────────

def load_image(path, max_size=None, color=False):
    img = Image.open(path)
    if color:
        img = img.convert("RGB")
    else:
        img = img.convert("L")
    if max_size is not None:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)


def save_image(arr, path):
    mode = "RGB" if arr.ndim == 3 else "L"
    Image.fromarray(arr, mode=mode).save(path)


def save_comparison(original, restored, output_path, params):
    """Zapisuje panel porównawczy oryginał vs. wynik."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")

        is_color = original.ndim == 3
        cmap = None if is_color else "gray"

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(original, cmap=cmap, vmin=0, vmax=255)
        axes[0].set_title("Oryginał (wejście)", fontsize=12)
        axes[0].axis("off")

        axes[1].imshow(restored, cmap=cmap, vmin=0, vmax=255)
        mode_str = params.get("color_mode", "grayscale")
        axes[1].set_title(
            f"Po odszumianiu\n"
            f"β={params['beta']}, σ={params['sigma']}, "
            f"L={params['levels']}, K={params['sweeps']}\n"
            f"tryb: {mode_str}",
            fontsize=10)
        axes[1].axis("off")

        diff = np.abs(original.astype(float) - restored.astype(float))
        diff_show = diff.mean(axis=2) if diff.ndim == 3 else diff
        im = axes[2].imshow(diff_show, cmap="hot", vmin=0, vmax=40)
        axes[2].set_title("Mapa różnic |oryginał − wynik|", fontsize=11)
        axes[2].axis("off")
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        mse = np.mean(diff**2)
        psnr = 20*np.log10(255/np.sqrt(mse)) if mse > 0 else 100.0
        fig.suptitle(
            f"Geman & Geman (1984) — Bayesian Restoration  |  "
            f"PSNR: {psnr:.2f} dB  |  "
            f"Urządzenie: {params.get('device','?')}",
            fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Zapisano: {output_path}  (PSNR={psnr:.2f} dB)")
    except ImportError:
        pass  # matplotlib opcjonalne


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MRF/Gibbs denoising — skala szarości i kolor RGB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Tryby kolorowe (--color-mode):
  independent   R, G, B oddzielnie — najszybszy
  luminance     tylko jasność Y, barwy bez zmian — dobry dla JPEG/ISO  [domyślny]
  joint         wspólny prior RGB — najlepsza jakość, najwolniejszy

Przykłady:
  python stochastic_relaxation_color.py --input foto.jpg --color
  python stochastic_relaxation_color.py --input foto.jpg --color --name wynik --output-dir ./wyniki
  python stochastic_relaxation_color.py --input foto.jpg --color --color-mode independent
  python stochastic_relaxation_color.py --input foto.jpg --color --color-mode joint --sweeps 30
  python stochastic_relaxation_color.py --input foto.jpg  # skala szarości (oryginalne zachowanie)

Pliki wyjściowe:
  <name>.png              — odszumiony obraz
  <name>_comparison.png  — panel porównawczy (oryginał / wynik / mapa różnic)
""")
    # ── oryginalne argumenty ─────────────────────────────────────────────────
    parser.add_argument("--input",        required=True,
                        help="Ścieżka do zdjęcia wejściowego")
    parser.add_argument("--output-dir",   default=None,
                        help="Folder zapisu wyników (domyślnie: ten sam co --input)")
    parser.add_argument("--name",         default=None,
                        help="Bazowa nazwa plików wyjściowych bez rozszerzenia "
                             "(domyślnie: <nazwa_wejścia>_denoised)")
    parser.add_argument("--levels",       type=int,   default=64)
    parser.add_argument("--beta",         type=float, default=7.0)
    parser.add_argument("--sigma",        type=float, default=20.0)
    parser.add_argument("--sweeps",       type=int,   default=150)
    parser.add_argument("--C",            type=float, default=6.0)
    parser.add_argument("--Tmin",         type=float, default=0.5)
    parser.add_argument("--neighborhood", type=int,   choices=[4, 8, 12], default=12)
    parser.add_argument("--max-size",     type=int,   default=512)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--device",       choices=["auto","cuda","cpu"], default="auto")
    # ── argumenty kolorowe ───────────────────────────────────────────────────
    parser.add_argument("--color",        action="store_true",
                        help="Przetwarzaj obraz kolorowy RGB (domyślnie: skala szarości)")
    parser.add_argument("--color-mode",
                        choices=["independent","luminance","joint"],
                        default="luminance",
                        help="Strategia obsługi kanałów RGB (domyślnie: luminance)")
    args = parser.parse_args()

    # ── ustal urządzenie ─────────────────────────────────────────────────────
    use_cuda = False
    if args.device in ("auto", "cuda"):
        use_cuda = cp is not None
    device_used = "cuda" if use_cuda else "cpu"

    # ── wczytaj obraz ────────────────────────────────────────────────────────
    img = load_image(args.input, max_size=args.max_size, color=args.color)
    H = img.shape[0]; W = img.shape[1]
    channels = img.shape[2] if img.ndim == 3 else 1
    print(f"Obraz: {W}×{H} px, {channels} kanał(ów)  →  urządzenie: {device_used}")

    t0 = time.time()

    # ── restauracja ──────────────────────────────────────────────────────────
    if args.color:
        assert img.ndim == 3, "Obraz nie ma 3 kanałów RGB – usuń --color"
        restorer = ColorStochasticRelaxation(
            img,
            n_levels=args.levels,
            beta=args.beta,
            sigma=args.sigma,
            neighborhood=args.neighborhood,
            mode=args.color_mode,
            use_cuda=use_cuda,
        )
        restored, energies = restorer.run(
            n_sweeps=args.sweeps, C=args.C, Tmin=args.Tmin, seed=args.seed)
        color_mode_used = args.color_mode
    else:
        # Oryginalne zachowanie: skala szarości
        gray = img if img.ndim == 2 else img[:,:,0]
        if args.device == "cpu":
            r = StochasticRelaxationCPU(gray, args.levels, args.beta,
                                        args.sigma, args.neighborhood)
            device_used = "cpu"
        else:
            try:
                r = StochasticRelaxationCUDA(gray, args.levels, args.beta,
                                             args.sigma, args.neighborhood)
                device_used = "cuda"
            except Exception:
                if args.device == "cuda":
                    raise
                r = StochasticRelaxationCPU(gray, args.levels, args.beta,
                                            args.sigma, args.neighborhood)
                device_used = "cpu"
        restored, energies = r.run(args.sweeps, args.C, args.Tmin, args.seed)
        color_mode_used = "grayscale"

    elapsed = time.time() - t0
    elapsed_str = f"{elapsed:.1f}s" if elapsed < 60 else f"{elapsed/60:.1f}min"

    # ── ustal ścieżki wyjściowe ──────────────────────────────────────────────
    input_path = Path(args.input)

    # Folder: --output-dir jeśli podany, w.p.p. ten sam co plik wejściowy
    out_dir = Path(args.output_dir) if args.output_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Nazwa bazowa: --name jeśli podana, w.p.p. <oryginalna_nazwa>_denoised
    base_name = args.name if args.name else (input_path.stem + "_denoised")

    output_path  = out_dir / (base_name + ".png")
    compare_path = out_dir / (base_name + "_comparison.png")

    # ── zapis wyników ────────────────────────────────────────────────────────
    save_image(restored, output_path)

    params = dict(levels=args.levels, beta=args.beta, sigma=args.sigma,
                  sweeps=args.sweeps, neighborhood=args.neighborhood,
                  max_size=args.max_size, color=args.color,
                  color_mode=color_mode_used, device=device_used,
                  elapsed=elapsed_str)
    save_comparison(img, restored, compare_path, params)

    print(f"Zapisano: {output_path}")
    print(f"Zapisano: {compare_path}")
    print(f"Urządzenie: {device_used}  |  Czas: {elapsed_str}")


if __name__ == "__main__":
    main()