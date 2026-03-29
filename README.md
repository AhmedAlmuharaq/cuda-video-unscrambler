<div align="center">

# CUDA Video Unscrambler — Jetson Nano

[![CUDA](https://img.shields.io/badge/CUDA-C++-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![C++](https://img.shields.io/badge/C++-14-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![CMake](https://img.shields.io/badge/CMake-3.10+-064F8C?style=for-the-badge&logo=cmake&logoColor=white)](https://cmake.org/)
[![Jetson Nano](https://img.shields.io/badge/Jetson_Nano-sm__53-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/embedded/jetson-nano)

**M1 IoT · Embedded Systems 2**
**Université Marie et Louis Pasteur, Montbéliard · 2024–2025**

[👤 GitHub Profile](https://github.com/AhmedAlmuharaq)

</div>

---

## Overview

A GPU-accelerated video unscrambler running on the **NVIDIA Jetson Nano**. Each frame of the input video has its rows permuted by a secret key `(r, s)` using the formula:

```
scrambledLine = (r + (2·s + 1) · originalLine)  mod  blockSize
```

The program **automatically recovers the key** via a two-stage brute-force GPU search, then applies the inverse permutation to every frame in real time, writing the clean video to `output_clean.avi`.

---

## Live Demo — Jetson Nano

<div align="center">
  <img src="images/demo.png" alt="Live unscrambled output on Jetson Nano monitor" width="65%"/>
</div>

*Unscrambled video displayed live at ~37 FPS directly on the Jetson Nano, with `r` and `s` overlay.*

---

## Full Pipeline

<div align="center">
  <img src="images/pipeline.png" alt="Real-Time Video Unscrambling Pipeline" width="85%"/>
</div>

| Step | Where | What happens |
|------|-------|-------------|
| 1 | CPU | Read scrambled frame with OpenCV |
| 2 | CPU → GPU | Convert to grayscale, upload to device |
| 3 | **GPU** | Coarse search — score ALL 32,768 keys |
| 4 | CPU | Select top-K candidates |
| 5 | **GPU** | Fine search — full frame, double precision |
| 6 | CPU | Choose best `(r, s)`, build permutation |
| 7 | **GPU** | Unscramble color frames with CUDA kernel |
| 8 | CPU | Display + write to output video |

---

## The Scrambling Formula

<div align="center">
  <img src="images/scrambling-formula.png" alt="Scrambling Formula" width="75%"/>
</div>

```
newLine = (r + (2·s + 1) · oldLine)  mod  blockSize
```

- `r ∈ [0, 255]` — offset parameter
- `s ∈ [0, 127]` — multiplier parameter
- **Key space: 256 × 128 = 32,768 combinations**
- Applied in power-of-two blocks when the frame height is not a power of two

---

## Key Recovery: Two-Stage GPU Search

<div align="center">
  <img src="images/key-search.png" alt="Brute-Force Key Search on GPU" width="75%"/>
</div>

<div align="center">
  <img src="images/coarse-fine-funnel.png" alt="Coarse to Fine Funnel" width="60%"/>
</div>

The key insight: **natural images have smooth, similar adjacent rows**. A wrong key produces random permutations → high row-difference score. The correct key gives aligned rows → low score.

---

### Stage 1 — Coarse GPU Search

<div align="center">
  <img src="images/coarse-phase.png" alt="Coarse Search Phase" width="85%"/>
</div>

- Evaluates **all 32,768 keys** in parallel
- Uses only the **top 200 rows** of the first frame (not full height)
- Samples every **10 pixels** horizontally (x-step = 10)
- Runs in batches of 512 keys to fit Jetson Nano memory
- Quickly filters out ~99.7% of bad keys

---

### Smoothness Score

<div align="center">
  <img src="images/score-formula.png" alt="Score Formula" width="75%"/>
</div>

<div align="center">
  <img src="images/two-stage.png" alt="Two-Stage Search Overview" width="75%"/>
</div>

```
score(r, s) = Σ_y Σ_x  ( I[rowScr(y)][x] − I[rowScr(y+1)][x] )²
```

- `rowScr(y)` = scrambled row index for clean row `y` under key `(r, s)`
- **Low score** = rows are similar = good key candidate
- **High score** = rows are random = bad key

---

### GPU Thread Architecture

<div align="center">
  <img src="images/gpu-threads.png" alt="GPU Thread Architecture" width="80%"/>
</div>

- **1 CUDA block = 1 key**
- 256 threads per block cooperate to accumulate partial sums over rows
- Shared-memory reduction to produce final score per key
- All keys scored in one GPU launch (batched)

---

### Stage 2 — Fine GPU Search

<div align="center">
  <img src="images/fine-phase.png" alt="Fine Search Phase" width="85%"/>
</div>

- Takes the **top 100 candidates** from coarse search
- Re-scores with **full frame height**, **all pixels** (no subsampling)
- Uses **double precision** accumulation for accuracy
- Selects the definitive `(r_best, s_best)` pair

---

## Permutation & Frame Unscrambling

<div align="center">
  <img src="images/permutation.png" alt="Permutation and GPU Unscrambling" width="85%"/>
</div>

Once the best key is found:

1. **CPU** builds the inverse permutation: `permScr2Clean[scrRow] = cleanRow`
2. **GPU** applies it to every color frame via `unscrambleKernel`
   - 2D thread grid: 32×32 threads per block
   - Each thread copies one pixel from scrambled row `y` → clean row `perm[y]`
3. Result written to `output_clean.avi` via OpenCV `VideoWriter`

---

## Build & Run

### Prerequisites

```
- NVIDIA Jetson Nano (Maxwell GPU, Compute Capability sm_53)
- CUDA Toolkit ≥ 10.2
- OpenCV 4.x
- CMake ≥ 3.10
- GCC / G++
```

### Build

```bash
mkdir build && cd build
cmake ..
make -j4
```

### Run

```bash
./unscrambler <path/to/scrambled_video.m4v>
# Output: output_clean.avi (same directory as binary)
```

Press **ESC** in the preview window to stop early.

---

## Project Structure

```
VideoUnscrambler/
├── main.cu                 CUDA source — full implementation
├── CMakeLists.txt          Build configuration (sm_53, OpenCV, CUDA)
├── IHear_scrambled.m4v     Input scrambled video
├── output_clean.avi        Unscrambled output (generated)
└── images/                 Diagrams & demo photos
```

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | CUDA C++14 |
| **GPU** | NVIDIA Jetson Nano (Maxwell, sm_53) |
| **Video I/O** | OpenCV 4 |
| **Build** | CMake 3.10+ |
| **Kernels** | Coarse scoring, Fine scoring, Unscramble |
| **Algorithms** | Brute-force key search, parallel reduction, image smoothness scoring |

---

## Key Numbers

| Parameter | Value |
|-----------|-------|
| Key space | 32,768 combinations |
| Coarse rows used | Top 200 |
| Coarse x-step | 10 pixels |
| Batch size | 512 keys/batch |
| Fine candidates | Top 100 |
| Threads/block | 256 |
| Unscramble grid | 32×32 threads |
| Output FPS | ~37 FPS on Jetson Nano |

---

## Author

<div align="center">

| | Name | Program | Links |
|--|------|---------|-------|
| 👤 | **Ahmed Almuharaq** | M1 IoT | [GitHub](https://github.com/AhmedAlmuharaq) · [LinkedIn](https://www.linkedin.com/in/almuharaqa/) |

**Institution:** Université Marie et Louis Pasteur, Montbéliard, France
**Year:** 2024–2025

</div>

---

<div align="center">

*Developed for academic purposes as part of the M1 Embedded Systems 2 curriculum.*

</div>
