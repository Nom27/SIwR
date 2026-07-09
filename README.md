# Odszumianie metodą MRF / Gibbs Sampling (CUDA)

Projekt pokazujący jedną i tę samą metodę probabilistyczną — **Markov Random Field (MRF)** z próbkowaniem Gibbsa i symulowanym wyżarzaniem (Simulated Annealing) — zastosowaną do dwóch różnych problemów:

1. **`mrf_robot.py`** — odszumianie mapy zajętości (occupancy grid) budowanej przez robota z danych lidaru.
2. **`Denoise.py`** — odszumianie zwykłych zdjęć (skala szarości lub RGB).

Obie implementacje mają wersję CPU (NumPy) i wersję **przyspieszoną na GPU (CuPy/CUDA)** — dzięki technice szachownicy (Red-Black Gibbs Sampling) próbkowanie wszystkich pikseli o tym samym kolorze szachownicy odbywa się równolegle, zamiast piksel po pikselu.

## Wspólna idea metody

Obraz/mapę traktujemy jako siatkę zmiennych losowych, gdzie każdy piksel ma:
- **człon danych (data term)** — jak bardzo dana etykieta pasuje do zaszumionej obserwacji,
- **człon gładkości (smoothness/clique term, sterowany parametrem `β`)** — karę za to, że sąsiednie piksele mają różne etykiety.

Sumę tych kar nazywamy **energią globalną** `U(x)`. Algorytm próbkuje nowe wartości pikseli zgodnie z rozkładem Boltzmanna (im niższa energia lokalna, tym większe prawdopodobieństwo), stopniowo obniżając **temperaturę `T`** (symulowane wyżarzanie) — na początku pozwala to na duże, "odważne" zmiany, a pod koniec algorytm się stabilizuje i domyka drobne detale. W efekcie zaszumiona mapa/obraz zamienia się w gładszą, bardziej prawdopodobną rekonstrukcję.

---

## 1. `mrf_robot.py` — odszumianie mapy robota (lidar)

### Na czym polega eksperyment

1. **Generowanie środowiska (`EnvironmentGenerator`)** — tworzone są syntetyczne mapy 2D: biuro z pokojami (`office`), magazyn z regałami (`warehouse`) i labirynt (`maze`). To jest "prawdziwa mapa" (ground truth).
2. **Symulacja lidaru (`LidarSensor`)** — na mapę nakładany jest szum: część komórek zostaje odwrócona (przeszkoda ↔ wolna przestrzeń), a część oznaczona jako "nieznana" (brak odczytu).
3. **Rekonstrukcja MRF na GPU (`OccupancyMRF`)** — zaszumiona mapa jest odszumiana metodą Gibbs Sampling + Simulated Annealing, licząc równolegle na karcie CUDA (CuPy).
4. **Planowanie trasy A\* (`AStarPlanner`)** — na zrekonstruowanej mapie robot planuje ścieżkę z punktu startowego do celu, dla porównania z trasą po mapie idealnej.
5. **Wizualizacja (`Visualizer`)** — generowany jest panel z mapą prawdziwą, zaszumioną, zrekonstruowaną i mapą błędów, a także wykresy energii/dokładności/temperatury w czasie.

### Wyniki — trzy mapy (oryginał / zaszumiona / odszumiona)

<img width="1262" height="423" alt="frame_0040" src="https://github.com/user-attachments/assets/d6e63a78-b434-4792-a45e-e5f68d29503d" />
<img width="1262" height="423" alt="frame_004" src="https://github.com/user-attachments/assets/c5b23c62-8a43-446d-b5fb-e24870169d97" />
<img width="1262" height="423" alt="frame_012" src="https://github.com/user-attachments/assets/bbd18f4b-f999-47e9-aeee-2652db1298de" />

### Wykresy energii, dokładności i temperatury

<img width="2474" height="1429" alt="mrf_office_cuda_result" src="https://github.com/user-attachments/assets/25e756d4-52f4-4f34-a84e-0237e0c597a2" />

### Uruchomienie

```bash
python mrf_robot.py
```

Skrypt uruchamia po kolei kilka eksperymentów (`office`, `warehouse`, `maze`) na dużych mapach (900×900), zapisując wyniki i klatki animacji do katalogu `results/`. Kluczowe parametry to `noise_rate` (poziom szumu lidaru), `beta` (siła wygładzania) oraz `n_sweeps` (liczba iteracji Gibbsa).

---

## 2. `Denoise.py` — odszumianie zdjęć

### Na czym polega

To ta sama metoda MRF/Gibbs + Simulated Annealing, ale zastosowana do zdjęć zamiast mapy zajętości:

- obraz jest **kwantyzowany** na `L` poziomów jasności (parametr `--levels`),
- każdy piksel dostaje etykietę poziomu, dobieraną tak, by minimalizować energię: odchylenie od oryginalnego koloru piksela (`σ`) + karę za niezgodność z sąsiadami (`β`),
- dostępny jest tryb skali szarości oraz **kolorowy RGB** w trzech wariantach (`independent` — kanały R/G/B osobno, `luminance` — wygładzanie tylko jasności, `joint` — wspólny prior międzykanałowy),
- podobnie jak w wersji dla robota, jest wariant CPU i CUDA (CuPy), z automatycznym wykrywaniem dostępności GPU.

### Wynik — oryginał / po odszumieniu / różnica

<img width="1527" height="552" alt="Zrzut ekranu 2026-07-09 210314" src="https://github.com/user-attachments/assets/b2c434d9-1f8d-4116-8ded-c5244dfda7ca" />

Panel porównawczy generowany automatycznie (`save_comparison`) pokazuje też metrykę **PSNR** (Peak Signal-to-Noise Ratio) między oryginałem a wynikiem.

### Uruchomienie

```bash
python Denoise.py --input zdjecie.jpg --color --color-mode luminance
```

Najważniejsze argumenty:

| Argument | Znaczenie |
|---|---|
| `--input` | ścieżka do zdjęcia wejściowego |
| `--color` | włącza tryb kolorowy (domyślnie: skala szarości) |
| `--color-mode` | `independent` / `luminance` / `joint` |
| `--levels` | liczba poziomów kwantyzacji jasności |
| `--beta` | siła wygładzania (człon gładkości) |
| `--sigma` | tolerancja na odchylenie od oryginalnego koloru |
| `--sweeps` | liczba iteracji Gibbsa |
| `--device` | `auto` / `cuda` / `cpu` |

Wyniki zapisywane są jako `<name>.png` (odszumiony obraz) oraz `<name>_comparison.png` (panel: oryginał / wynik / różnica).

---

## Przyspieszenie CUDA

W obu skryptach kluczowa pętla próbkowania Gibbsa została zrównoleglona na GPU przy użyciu **CuPy** i techniki szachownicy (piksele dzielone na dwie niezależne grupy — "czerwone" i "czarne" — które można aktualizować jednocześnie, bo nie są swoimi sąsiadami). Dzięki temu duże mapy (900×900) czy zdjęcia liczą się rzędy wielkości szybciej niż na CPU, co w wersji dla robota pozwoliło przeprowadzić eksperymenty na dużo większych mapach niż byłoby to praktyczne bez GPU.

## Wymagania

```bash
pip install numpy scipy matplotlib pillow cupy-cuda12x
```

(`cupy-cuda12x` dobierz zgodnie z wersją CUDA na swojej karcie — bez CuPy oba skrypty automatycznie przełączają się na wersję CPU, gdzie jest to zaimplementowane, lub zgłoszą brak CUDA.)
