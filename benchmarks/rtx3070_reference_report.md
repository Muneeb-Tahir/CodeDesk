# Stage 5 Hardware Benchmark Report (RTX 3070 Laptop 8 GB)

- **Test Environment:** Windows 11, Intel Core i7-12700H (14C / 20T), `15.7 GB` usable DDR5 RAM, NVIDIA GeForce RTX 3070 Laptop GPU (`8,192 MB` GDDR6 VRAM)
- **Runtime:** Ollama `0.40.19` (`llamacpp` runner), `temperature=0.0`, `think=False`, 1 warmup request before each measured cell
- **Context Override Guarantee:** `options.num_ctx` was omitted on every request; `Active Ctx` below was read directly from Ollama `GET /api/ps` (`context_length`)

---

## Full 16-Cell Measured Matrix (`qwen3.5:9b`, `Q4_K_M`)

| Experiment | Model (Quant) | Active Ctx | Conc. | TTFT p50 (s) | TTFT max (s) | Decode tok/s | Aggregate tok/s | GPU VRAM (MB) | Ollama VRAM (MB) | Sys RAM (MB) | CPU / GPU Split | 20-Q Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| `quant_4bit` | `qwen3.5:9b` (Q4_K_M) | 8192 | 1 | 0.313 | 0.313 | 46.3 | 39.2 | 6378.0 | 5338.6 | 12664 | 12.3% CPU / 87.7% GPU | **15/20 (75.0%)** |
| `ctx_2048` | `qwen3.5:9b` (Q4_K_M) | 2048 | 1 | 0.407 | 0.407 | 53.2 | 41.7 | 6322.0 | 5280.6 | 11654 | 0.0% CPU / 100.0% GPU | - |
| `ctx_8192` | `qwen3.5:9b` (Q4_K_M) | 8192 | 1 | 0.301 | 0.301 | 49.0 | 41.3 | 6378.0 | 5338.6 | 11829 | 12.3% CPU / 87.7% GPU | - |
| `ctx_16384` | `qwen3.5:9b` (Q4_K_M) | 16384 | 1 | 0.352 | 0.352 | 35.7 | 30.8 | 6374.0 | 5337.9 | 12249 | 16.3% CPU / 83.7% GPU | - |
| `ctx_32768` | `qwen3.5:9b` (Q4_K_M) | 32768 | 1 | 0.403 | 0.403 | 26.8 | 23.6 | 6484.0 | 5447.8 | 12614 | 22.1% CPU / 77.9% GPU | - |
| `kv_f16_ctx16384` | `qwen3.5:9b` (Q4_K_M) | 16384 | 1 | 0.344 | 0.344 | 36.0 | 31.1 | 6374.0 | 5337.9 | 12118 | 16.3% CPU / 83.7% GPU | - |
| `kv_q8_0_ctx16384` | `qwen3.5:9b` (Q4_K_M) | 16384 | 1 | 0.500 | 0.500 | 48.7 | 37.2 | 6468.0 | 5428.1 | 11752 | 12.3% CPU / 87.7% GPU | - |
| `par1_conc1` | `qwen3.5:9b` (Q4_K_M) | 4096 | 1 | 0.521 | 0.521 | 49.9 | 37.6 | 6388.0 | 5346.6 | 11596 | 0.0% CPU / 100.0% GPU | - |
| `par1_conc4` | `qwen3.5:9b` (Q4_K_M) | 4096 | 4 | 2.393 | 4.548 | 58.5 | 54.3 | 6396.0 | 5346.6 | 11892 | 0.0% CPU / 100.0% GPU | - |
| `par1_conc8` | `qwen3.5:9b` (Q4_K_M) | 4096 | 8 | 5.124 | 10.164 | 59.5 | 55.6 | 6396.0 | 5346.6 | 12346 | 0.0% CPU / 100.0% GPU | - |
| `par2_conc1` | `qwen3.5:9b` (Q4_K_M) | 4096 | 1 | 0.290 | 0.290 | 49.4 | 41.8 | 6420.0 | 5381.7 | 11584 | 12.2% CPU / 87.8% GPU | - |
| `par2_conc4` | `qwen3.5:9b` (Q4_K_M) | 4096 | 4 | 1.228 | 2.396 | 40.4 | 74.1 | 6420.0 | 5381.7 | 11818 | 12.2% CPU / 87.8% GPU | - |
| `par2_conc8` | `qwen3.5:9b` (Q4_K_M) | 4096 | 8 | 3.344 | 6.522 | 41.5 | 75.4 | 6438.0 | 5381.7 | 12277 | 12.2% CPU / 87.8% GPU | - |
| `par4_conc1` | `qwen3.5:9b` (Q4_K_M) | 4096 | 1 | 0.321 | 0.321 | 36.8 | 32.1 | 6478.0 | 5441.5 | 11896 | 16.2% CPU / 83.8% GPU | - |
| `par4_conc4` | `qwen3.5:9b` (Q4_K_M) | 4096 | 4 | 0.492 | 0.495 | 21.8 | 77.9 | 6482.0 | 5441.5 | 12161 | 16.2% CPU / 83.8% GPU | - |
| `par4_conc8` | `qwen3.5:9b` (Q4_K_M) | 4096 | 8 | 2.563 | 4.899 | 20.8 | 74.6 | 6482.0 | 5441.5 | 12774 | 16.2% CPU / 83.8% GPU | - |

*(Repeat KV-cache verification run on `2026-12-11T07:23:59Z`: `kv_f16_ctx16384` = `37.1 tok/s` at `16.3% CPU / 83.7% GPU` vs `kv_q8_0_ctx16384` = **`49.5 tok/s` (+33.4%)** at `12.3% CPU / 87.7% GPU`.)*

---

## Engineering Analysis

1. **Context Window vs. GPU->CPU Spillover:** At `2048` tokens, `qwen3.5:9b` (`Q4_K_M`) runs **`100% GPU` at `53.2 tok/s`**. Expanding `OLLAMA_CONTEXT_LENGTH` to `32768` expands the KV cache until **`22.1%` of layers spill to DDR5 CPU RAM**, cutting decode speed by **49.6%** (`26.8 tok/s`) because autoregressive decode is memory-bandwidth bound (~448 GB/s GDDR6 vs ~65 GB/s DDR5).
2. **KV Cache Quantisation (`f16` vs `q8_0` + Flash Attention):** At `16384` context, switching `OLLAMA_KV_CACHE_TYPE` from `f16` to `q8_0` cuts KV memory in half, saves ~370 MB host RAM, pulls `4%` of model layers back onto the GPU (`83.7% -> 87.7% GPU`), and boosts decode throughput by **+33% to +35%** (`36.0–37.1` -> `48.7–49.5 tok/s`).
3. **Continuous Batching (`OLLAMA_NUM_PARALLEL`):** Serving 4 concurrent requests (`c=4`), `NUM_PARALLEL=1` serializes requests (`TTFT max = 4.55s`, aggregate `54.3 tok/s`). `NUM_PARALLEL=2` boosts aggregate throughput to **`74.1 tok/s`** while keeping individual stream speed fast (`40.4 tok/s`). `NUM_PARALLEL=4` slashes 4-user tail TTFT **9.2×** (`0.495s`) and reaches **`77.9 tok/s`** aggregate throughput, at the cost of `21.8 tok/s` per stream due to the 4-slot KV allocation.
