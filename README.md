# SparTen-Style Sparse CNN Accelerator Simulator (MNIST)

A C-based cycle-, energy-, and bandwidth-level simulator of a **16-PE SparTen-style sparse CNN accelerator** running a pruned INT8 CNN on the MNIST handwritten digit recognition dataset.

Built for **CS6886W (System Engineering for Deep Learning) — Assignment 3**, Department of Computer Science and Engineering, IIT Madras.

> **References**
> - A. Gondimalla et al., *"SparTen: A Sparse Tensor Accelerator for Convolutional Neural Networks"*, MICRO 2019 (Inner-product / output-stationary dataflow).
> - A. Parashar et al., *"SCNN: An Accelerator for Compressed-sparse Convolutional Neural Networks"*, ISCA 2017 (Outer-product / Cartesian-product dataflow).

---

## Table of Contents

1. [Project Overview & Learning Objectives](#1-project-overview--learning-objectives)
2. [Repository Structure](#2-repository-structure)
3. [Pruned INT8 MNIST Network Architecture](#3-pruned-int8-mnist-network-architecture)
4. [SparTen Hardware & Simulation Model](#4-sparten-hardware--simulation-model)
5. [Implementation Requirements (8 TODOs)](#5-implementation-requirements-8-todos)
6. [Building, Running & Verification](#6-building-running--verification)
7. [Required Experiments (E1–E4)](#7-required-experiments-e1e4)
8. [Report Specification (Q1–Q8)](#8-report-specification-q1q8)
9. [Submission Guidelines & Grading Rubric](#9-submission-guidelines--grading-rubric)

---

## 1. Project Overview & Learning Objectives

This project lowers every layer of a real pruned INT8 MNIST CNN into a matrix multiplication (GEMM), tiles it for a 16-PE sparse hardware accelerator, executes each layer using both **inner-product (SparTen)** and **outer-product (SCNN)** loop orders, and profiles latency, PE utilization, energy, power, and roofline bounds.

```mermaid
flowchart LR
    IMG["MNIST INT8 Image (28x28x1)"] --> LOW["Layer Lowering (im2col / FC GEMM)"]
    LOW --> TILE["Tiling (TILE_ROWS x 16 x TILE_COLS)"]
    TILE --> INNER["Inner Product (SparTen, 16 PEs)"]
    TILE --> OUTER["Outer Product (SCNN, 16 PEs)"]
    INNER --> POST["Post-Process (Bias, Requant, ReLU, MaxPool)"]
    POST --> NEXT["Next Layer / Argmax Prediction"]
    INNER --> PROF["Metrics & Roofline (Table, CSV, SVG)"]
    OUTER --> PROF
```

### Learning Objectives
- Lower 2D convolution (`im2col`) and fully-connected layers into GEMM (`C = A × B`).
- Map GEMM workloads onto a fixed 16-PE array using tiling and compare **inner-product** vs. **outer-product** loop orders.
- Build an event-counting simulator (useful MACs, cycles, SRAM bytes) and compute latency, PE utilization, energy, power, and roofline metrics.
- Interpret roofline plots to identify compute vs. memory bottlenecks per layer.
- Quantify how much dense CNN computation is eliminated by sparsity and explain why practical speedup is lower than theoretical sparsity reduction.

---

## 2. Repository Structure

| File | Description | Editable? |
|---|---|---|
| `sparten.c` | Top-level simulator containing batch execution machinery, network driver, reference checks, post-processing (bias, requantization, ReLU, 2×2 max-pool), CSV/SVG roofline writers, sanity checks, and the **8 TODOs**. | **Yes** (complete the 8 TODOs; helper functions allowed; keep given code intact) |
| `pe.h` | PE-level simulator modeling one SparTen compute unit: `SparseVector`, `encode()`, `vector_bytes()`, `PriorityEncoder`, `prefix_sum()`, `chunk_cycles()`, `pe_inner()`, `pe_outer()`, and RTL timing/energy constants. | **No** |
| `mnist_model.h` | Pruned INT8 CNN weights, INT32 biases, and fixed-point requantization multipliers/shifts (`train_mnist.py` output). | **No** |
| `mnist_images.h` | 100 MNIST test images (`unsigned char test_images[100][784]`, quantized as `pixel / 2` in `[0, 127]`), `test_labels[100]`, and `golden_predictions[100]`. | **No** |
| `ASSIGNMENT.pdf` | Official assignment specification, figures, worked examples, experiments, report questions, and grading rubric. | Reference only |
| `README.md` | Project documentation and requirement specification. | Documentation |

---

## 3. Pruned INT8 MNIST Network Architecture

- **Reference Accuracy (10,000 MNIST test images):** Float32 = `98.29%`, INT8 = `98.25%`.
- **Embedded Evaluation Set:** `100` test images (`NUM_TEST_IMAGES = 100`). When TODOs 1–4 are implemented correctly, accuracy and golden-prediction match both reach `100/100`.
- **Tensor & Matrix Layouts:**
  - Feature maps (`Tensor`): channel-last `data[y][x][c]` accessed via `PIXEL(t, y, x, c)`.
  - Matrices (`Matrix`): row-major `data[r][c]` accessed via `AT(m, r, c)`.
- **Requantization (for `SHIFT != 0`):**
  ```c
  out = clamp(((int64_t)acc * MULT + (1LL << (SHIFT - 1))) >> SHIFT, 0, 127); // ReLU + INT8 clamp
  ```

### Layer-by-Layer Specification

| Layer | Type | Input Shape | Weight Tensor Layout (Count) | Weight Density | Lowered GEMM (`rows × depth × cols`) | Dense MACs / Image | Post-Processing | `MULT` | `SHIFT` |
|---|---|---|---|---|---|---|---|---|---|
| `conv1` | 3×3 Conv (stride 1, pad 1) | `28 × 28 × 1` | `[8][3][3][1]` (72) | `0.694` | `784 × 9 × 8` | `56,448` | +bias, requant, ReLU, 2×2 max-pool → `14×14×8` | `30675` | `24` |
| `conv2` | 3×3 Conv (stride 1, pad 1) | `14 × 14 × 8` | `[16][3][3][8]` (1,152) | `0.300` | `196 × 72 × 16` | `225,792` | +bias, requant, ReLU, 2×2 max-pool → `7×7×16` | `47347` | `24` |
| `fc1` | Fully Connected | `7 × 7 × 16` (784) | `[32][784]` (25,088) | `0.200` | `1 × 784 × 32` | `25,088` | +bias, requant, ReLU → `1×1×32` | `13404` | `24` |
| `fc2` | Fully Connected | `32` | `[10][32]` (320) | `0.500` | `1 × 32 × 10` | `320` | +bias → raw INT32 logits (no ReLU/clamp) | `0` | `0` |

---

## 4. SparTen Hardware & Simulation Model

### System Constants & Compile-Time Parameters

| Macro | Default | Description |
|---|---|---|
| `NUM_PES` | `16` | Number of processing elements (compute units) |
| `PE_VECTOR_LENGTH` / `TILE_DEPTH` | `16` | Values per SparseMap vector / tile depth (`_Static_assert(TILE_DEPTH == 16)`) |
| `TILE_ROWS`, `TILE_COLS` | `4`, `4` | Output tile dimensions (`_Static_assert(TILE_ROWS * TILE_COLS == 16)`) |
| `CLOCK_MHZ` | `800` | Accelerator clock frequency (800 MHz) |
| `BYTES_PER_CYCLE` | `16` | On-chip SRAM 128-bit port bandwidth (16 bytes/cycle) |
| `PSUM_BYTES` | `4` | Size of one INT32 partial sum (4 bytes) |
| `PEAK_OPS_PER_CYCLE` | `32` | Peak compute: `16 MACs/cycle × 2 ops/MAC` |
| `NUM_IMAGES` | `100` | Number of MNIST test images evaluated |

### SparseMap Storage Format (`pe.h`)
- Each vector of up to 16 elements is stored as a **16-bit SparseMap** (`uint16_t mask`, where bit `i = 1` iff element `i ≠ 0`) followed by its non-zero INT8 values packed in order (`values[]`, length `count`).
- **SRAM Storage Cost (`vector_bytes()`):** `2 + count` bytes (`SPARSEMAP_BYTES = 2`), even if the vector has fewer than 16 elements or zero non-zeros.

### Processing Element Operations
- **Inner Product (`pe_inner` — SparTen):**
  1. Priority encoder initializes with `mask_a & mask_b`; each cycle it issues the lowest set bit position (a match) and clears that bit.
  2. Two prefix-sum units count 1s below that position in `mask_a` and `mask_b` to locate each value in its packed array.
  3. The accumulator fetches both values, multiplies, and accumulates.
- **Outer Product (`pe_outer` — SCNN-style):**
  - Walks the set bits of `mask_a` and `mask_b` in order and computes the Cartesian product of every non-zero pair (no bitmask AND, no prefix sums).
  - Accumulates into `partial_sums[r * cols + c]` and increments `accumulator_load[r * cols + c]`.
  - Both loop orders use SparseMap in this simulator to isolate the effect of loop order.

### Timing & Batch Execution Model
- **Per-Chunk PE Latency (measured on RTL):**
  - Chunk with `m > 0` useful MACs: `m + 8` cycles (`PIPELINE_FILL_DRAIN_CYCLES = 8`).
  - Empty chunk (`m = 0`): `7` cycles (`EMPTY_CHUNK_CYCLES = 7`).
  - Outer product uses the same pipeline timing with 1 product/cycle in place of 1 match/cycle.
- **Batch Barrier & Stall Overlap (`end_batch()`):**
  - One tile runs as one batch of up to 16 PE tasks with **no load balancing** (barrier before next batch).
  - Outer product accumulators add at most 1 value per cycle per output (`busiest_accumulator`).
  - `compute_cycles = max(slowest_pe, busiest_accumulator)`
  - `memory_cycles = ceil(batch_bytes / BYTES_PER_CYCLE)`
  - Transfers overlap with computation: `batch_cycles = max(compute_cycles, memory_cycles)`
  - A batch is counted as memory-bound iff `memory_cycles > compute_cycles`.

### Energy Model (`pe.h`)
Derived from **Table 4 of the SparTen paper** (one 32-PE cluster at 45 nm, 800 MHz, `118.3 mW` total). Energy per match is `power_mW / (32 × 0.8 GHz)` in picojoules (pJ), with prefix sums and priority encoder scaled by `16 / 128` for 16-bit SparseMaps. Pipeline fill/drain cycles and idle PEs consume `0` energy.

| Component | 32-PE Power (mW) | Width Scale | Energy per Match (pJ) | Used In |
|---|---:|---:|---:|---|
| Prefix sums (both) | `48.00` | `16/128` | `0.234375` | Inner only |
| Priority encoder | `6.40` | `16/128` | `0.031250` | Chunk start, Inner, Outer |
| MAC | `13.82` | `1` | `0.539844` | Inner, Outer |
| Operand buffers | `19.20` | `1` | `0.750000` | Inner, Outer |
| Permute network | `10.60` | `1` | `0.414063` | Outer only |
| Other PE logic | `20.28` | `1` | `0.792188` | Inner, Outer |
| **Total per Inner Match** | — | — | **`2.347656`** | `pe_inner` (`+ 0.03125` chunk start) |
| **Total per Outer Product** | — | — | **`2.527344`** | `pe_outer` (`+ 0.03125` chunk start) |

### Roofline Model
- **Compute Roof:** `PEAK_OPS_PER_CYCLE = 32 ops/cycle`.
- **Memory Roof:** `BYTES_PER_CYCLE × intensity` (default `16 × intensity`).
- **Ridge Point:** `32 / 16 = 2.0 ops/byte` (for default bandwidth).

---

## 5. Implementation Requirements (8 TODOs)

All implementation work goes inside `sparten.c`.

> **Recommended Implementation Order:** `1, 2` (lowering checks pass) → `3, 4` (inner-product check passes; accuracy reaches `100/100`) → `5` (outer-product check passes) → `6, 7, 8` (no `WARNING` lines; byte counts match worked examples).

### TODO 1 — `lower_fc` (5 marks)
```c
void lower_fc(const Layer *L, const Tensor *in, Matrix *A, Matrix *B)
```
- `A` has shape `1 × L->in_channels`, populated by flattening the channel-last input tensor `in` in its stored order.
- `B` has shape `L->in_channels × L->out_channels`, where `AT(B, d, o)` is the weight connecting input `d` to output `o`.
- `L->weights` is stored output-major (`[out][in]`): all weights of output 0, then output 1, etc.
- **Verification:** `A × B` matches `reference_layer()`.

### TODO 2 — `lower_conv` (10 marks)
```c
void lower_conv(const Layer *L, const Tensor *in, Matrix *A, Matrix *B)
```
- Lower a `3 × 3` convolution (stride `1`, padding `1`) via **im2col**.
- `A` has shape `(in->height * in->width) × (9 * L->in_channels)`:
  - One row per output pixel position `(y, x)` in row-major order.
  - Columns ordered as `(filter_row, filter_col, channel)` matching `L->weights`.
  - Window elements outside image bounds are `0` (already zero-initialized).
- `B` has shape `(9 * L->in_channels) × L->out_channels`: one column per output filter `k`, matching `L->weights[k][filter_row][filter_col][channel]`.
- **Verification:** `A × B` matches `reference_layer()`.

### TODO 3 — `load_tile` (5 marks)
```c
void load_tile(const Matrix *A, const Matrix *B, int row0, int depth0, int col0,
               int a[TILE_ROWS][TILE_DEPTH], int b[TILE_DEPTH][TILE_COLS])
```
- Copy `A[row0 .. row0+TILE_ROWS-1][depth0 .. depth0+15]` into `a` and `B[depth0 .. depth0+15][col0 .. col0+TILE_COLS-1]` into `b`.
- Out-of-bounds elements (partial edge tiles) remain `0` (`a` and `b` are pre-zeroed via `memset`).
- **Verification:** Tested through TODOs 4 and 5.

### TODO 4 — `gemm_inner` (10 marks)
```c
void gemm_inner(const Matrix *A, const Matrix *B, Matrix *C)
```
- **Output-stationary (SparTen) loop order:** Iterate over output tiles `(row0, col0)` of `C`, and for each output tile iterate over depth tiles `depth0` in steps of `TILE_DEPTH` (`16`).
- Each depth tile is one batch (`start_batch()` ... `end_batch()`).
- Within a batch, PE `(r, c)` (PE index `r * TILE_COLS + c`) owns output `(row0 + r, col0 + c)`:
  - Encodes row `r` of `a` (16 values) and column `c` of `b` (16 values) with `encode()`.
  - Calls `pe_task_inner()` and adds the result to that output's running sum.
  - Every PE whose output lies inside `C` (`row0 + r < C->rows && col0 + c < C->cols`) **must** receive a task even if both vectors are all zeros. PEs outside `C` get no task.
- Write finished outputs to `C` after the final depth tile completes.
- **Verification:** `C` matches `dense_gemm()`; network accuracy reaches `100/100`.

### TODO 5 — `gemm_outer` (10 marks)
```c
void gemm_outer(const Matrix *A, const Matrix *B, Matrix *C)
```
- **Cartesian-product (SCNN) loop order:** `depth0` is the **outermost** loop; for each depth tile, iterate over all output tiles `(row0, col0)` of `C`. Each `(depth0, row0, col0)` tile is one batch (`start_batch()` ... `end_batch()`).
- Within a batch, PE `k` (`0 <= k < TILE_DEPTH`) handles depth index `depth0 + k`:
  - Encodes column `k` of `a` (`TILE_ROWS` values) and row `k` of `b` (`TILE_COLS` values) with `encode()`.
  - Calls `pe_task_outer(k, &col_a, &row_b, partial_sums)`.
  - Every PE with `depth0 + k < A->cols` **must** receive a task even if both vectors are all zeros. PEs past `A->cols` get no task.
- After each batch, accumulate `partial_sums[r][c]` into `AT(C, row0 + r, col0 + c)` for valid outputs (`C` starts at zero).
- **Verification:** `C` matches `dense_gemm()`.

### TODO 6 — `layer_metrics` (5 marks)
```c
Metrics layer_metrics(const Stats *s, int num_images)
```
Compute per-image profiling metrics from `Stats` (totals across `num_images`; energy stored in pJ; return all zeros if `s->cycles == 0`):
- `cycles`: `s->cycles / num_images`
- `time_us`: latency per image in microseconds at `CLOCK_MHZ` (`cycles / CLOCK_MHZ`)
- `utilization`: fraction of all PE-cycles spent on useful MACs (`s->macs / (NUM_PES * s->cycles)`)
- `macs_per_cycle`: useful MACs per cycle (`s->macs / s->cycles`)
- `energy_nj`: energy per image in nanojoules (`(s->energy_pj / 1000.0) / num_images`)
- `power_mw`: average power in milliwatts while the layer runs (`energy_nj / time_us`, since `1 nJ / 1 µs = 1 mW`)

### TODO 7 — SRAM Byte Counting inside `gemm_inner` & `gemm_outer` (10 marks)
Call `count_bytes(n)` before every `end_batch()` using `vector_bytes(&v)` and `PSUM_BYTES` (`4`):
- **Inner Product (`gemm_inner`):**
  - Each row vector of `a` and each column vector of `b` is read **once** from SRAM and broadcast to all PEs sharing it. Count only rows/columns belonging to outputs inside `C`.
  - On the **last depth tile**, add `PSUM_BYTES` for each finished output written to `C`.
- **Outer Product (`gemm_outer`):**
  - Every active PE (`depth0 + k < A->cols`) reads its own column vector of `a` and row vector of `b` — count both per active PE.
  - After **every** depth tile, add `PSUM_BYTES` written for each tile output inside `C`.
  - Starting from the **second depth tile** (`depth0 > 0`), also add `PSUM_BYTES` read for each tile output inside `C`.

#### Worked Verification Examples (from `ASSIGNMENT.pdf`)

1. **Inner Product Example:** `4 × 16 × 4` tile at bottom edge of `C` (2 valid rows, 4 valid columns, last depth tile):
   - 2 valid rows of `A` (5 and 3 non-zeros): `(2 + 5) + (2 + 3) = 12 bytes`
   - 4 valid columns of `B` (4, 0, 6, 2 non-zeros): `(2 + 4) + (2 + 0) + (2 + 6) + (2 + 2) = 20 bytes`
   - Outputs written (last depth tile, `2 × 4 = 8` outputs): `8 × 4 = 32 bytes`
   - **Total:** `64 bytes` → `ceil(64 / 16) = 4 memory cycles`. *(Note: counting per PE instead of broadcast would erroneously count 16 vectors instead of 6.)*

2. **Outer Product Example:** `A` has depth `26`, second depth tile (`depth0 = 16`, so 10 active PEs), all 16 outputs inside `C`:
   - 10 columns of `A` (17 non-zeros total): `10 × 2 + 17 = 37 bytes`
   - 10 rows of `B` (23 non-zeros total): `10 × 2 + 23 = 43 bytes`
   - Partial sums (not first depth tile → 16 written + 16 read): `(16 + 16) × 4 = 128 bytes`
   - **Total:** `208 bytes` → `ceil(208 / 16) = 13 memory cycles`.

### TODO 8 — `roofline_point` (5 marks)
```c
RooflinePoint roofline_point(const Stats *s)
```
Count each MAC as `2` operations (`ops = 2.0 * s->macs`). Return all zeros if `s->bytes == 0 || s->cycles == 0`:
- `intensity`: `ops / s->bytes` (operations per byte moved)
- `achieved`: `ops / s->cycles` (operations per cycle achieved)
- `attainable`: `min(BYTES_PER_CYCLE * intensity, PEAK_OPS_PER_CYCLE)`
- `memory_bound`: `1` if `BYTES_PER_CYCLE * intensity < PEAK_OPS_PER_CYCLE`, else `0`

---

## 6. Building, Running & Verification

### Compilation & Execution Commands

```bash
# Baseline run (4x16x4 tile, 16 bytes/cycle, 100 images)
gcc -O2 -Wall sparten.c -o sparten -lm && ./sparten

# Alternate tile shape (must satisfy TILE_ROWS * TILE_COLS == 16)
gcc -O2 -Wall -DTILE_ROWS=2 -DTILE_COLS=8 sparten.c -o sparten -lm && ./sparten

# Alternate SRAM bandwidth
gcc -O2 -Wall -DBYTES_PER_CYCLE=8 sparten.c -o sparten -lm && ./sparten

# Quick run on fewer images
gcc -O2 -Wall -DNUM_IMAGES=5 sparten.c -o sparten -lm && ./sparten
```

### Outputs Produced
- **Console output:** accuracy, golden-prediction match, check failure count, per-layer profiling table, roofline table, and sanity-check summary.
- **`roofline.csv`:** machine-readable metrics (`layer,dataflow,tile_rows,tile_cols,ops_per_image,bytes_per_image,cycles_per_image,intensity,achieved,attainable,bound`).
- **`roofline.svg`:** log-log roofline plot (`0.1` to `100` on both axes; blue circles = inner product, orange squares = outer product; open in any web browser).

### Built-in Checks
1. **Functional Correctness (`CHECK` lines):** Executed on image 0; validates TODOs 1–2 against `reference_layer()` and TODOs 3–5 against `dense_gemm()`. Returns exit code `1` if any check fails.
2. **Sanity Checks (`WARNING` lines):** Checks impossible metric ranges (e.g., utilization outside `(0, 1]`, MACs/cycle > `16`, non-positive time/energy/power, impossible SRAM byte totals, `achieved > attainable`, or ridge-point disagreement). Passing sanity checks ensures plausibility, not exactness — always cross-check with the worked examples and Experiment E4.

---

## 7. Required Experiments (E1–E4)

After completing all 8 TODOs, run and record results for:

| ID | Experiment | Configuration / Method |
|---|---|---|
| **E1** | Baseline | Default run (`TILE_ROWS=4`, `TILE_COLS=4`, `BYTES_PER_CYCLE=16`, `NUM_IMAGES=100`). |
| **E2** | Tile Shape Sweep | `TILE_ROWS × TILE_COLS` ∈ `{1×16, 2×8, 4×4, 8×2, 16×1}`. |
| **E3** | Bandwidth Sweep | `BYTES_PER_CYCLE` ∈ `{4, 8, 16, 32, 64}` with default `4 × 16 × 4` tile. |
| **E4** | Hand-Verified Batch | For **image 0, `conv1`, first batch of `gemm_inner` (`row0 = col0 = depth0 = 0`)**: print the match count (`popcount(mask_a & mask_b)`) of all 16 PE tasks, calculate compute cycles, SRAM bytes, and memory cycles by hand, and verify against simulator output. |

---

## 8. Report Specification (Q1–Q8)

- **Format & Page Limit:** **2 pages of text** + **at most 2 pages of figures and tables** (roofline plot, tile-shape sweep, bandwidth sweep).
- **Expectation:** Every answer must cite numbers from your own simulator runs and explain the **underlying cause**, not merely state the observation.

| Q# | Topic | Required Analysis | Marks |
|---|---|---|---:|
| **Q1** | Validation | How you verified simulator correctness; include the E4 hand calculation vs. simulator comparison. | 5 |
| **Q2** | Where the cycles go | Compare ideal `sparse MACs / 16` cycles against measured cycles per layer; break down the gap into pipeline fill/drain, waiting for the slowest PE, PEs idle in partial tiles, and memory stalls. | 6 |
| **Q3** | Inner vs. Outer product | Identify the faster loop order for each layer and explain why using batch counts, SRAM bytes, and the outer-product accumulator limit (specifically analyzing `conv1` and `fc1`). | 5 |
| **Q4** | Roofline | Include the roofline plot. Every layer lies left of the ridge, yet inner product reaches only part of its roof with almost no memory-bound batches — explain what actually limits each layer. | 6 |
| **Q5** | Tile shape (E2) | Explain how tile shape impacts operand reuse (bytes) and idle PEs; identify the best tile per layer and compute the speedup if each layer used its optimal tile. | 6 |
| **Q6** | Bandwidth (E3) | Identify the bandwidth at which each dataflow stops speeding up and explain why. | 4 |
| **Q7** | Energy | Identify which dataflow consumes less energy per image and explain the root cause. | 3 |
| **Q8** | One improvement | Propose one hardware or mapping improvement (e.g., longer chunks, barrier-free PEs, load balancing, or batching images in FC layers) and estimate its impact using numbers from your simulator. | 5 |

---
