# CUDA Streaming FFT Benchmark

Benchmark real-to-complex streaming FFT throughput and PCIe transfer time using cuFFT. Written by `GPT-5.1-Codex-Max` for LFT3 exploratory work. 

## Requirements
- NVIDIA GPU with CUDA support
- CUDA Toolkit (nvcc, cuFFT)
- Linux environment (tested)

## Build
```
make
```
(Overrides: `NVCC`, `NVCCFLAGS`, `TARGET`.)

## Usage
```
./fft_benchmark [options]
```
Options:
- `-p, --pow <10-22>`: radix-2 exponent (FFT size = 2^p)
- `-n, --total <int>`: total FFTs to run (default 1024)
- `-b, --batch <int>`: FFTs per batch (default 32)
- `-i, --in-bits <8|16|32>`: input bit depth (32 uses float)
- `-o, --out-bits <16|32>`: output bit depth (32 uses float complex)
- `--pinned` / `--no-pinned`: use pinned host memory (default on)
- `-h, --help`: show help

Constraint: `total FFTs` must be a multiple of `batch size` (current implementation).

## What It Does
- Pre-generates random real input on host
- Copies input to GPU in batches (timed separately)
- Converts to float on device, runs batched cuFFT R2C, optionally converts output to int16 (real component only)
- Discards results
- Reports copy time, compute time (convert + FFT + optional output convert), and overall throughput (Msamples/s)

## Examples
Run 2^12 FFTs, 2048 total, batch 64, 16-bit input to 32-bit output:
```
./fft_benchmark -p 12 -n 2048 -b 64 -i 16 -o 32
```
PCIe sensitivity (unpinned host):
```
./fft_benchmark -p 14 -n 4096 -b 128 --no-pinned
```
Measure small 8-bit inputs with 16-bit output conversion:
```
./fft_benchmark -p 10 -n 8192 -b 256 -i 8 -o 16
```

## Files
- [main.cu](main.cu): benchmark implementation
- [Makefile](Makefile): build rules
- [fft_sweep.py](fft_sweep.py): helper to sweep p, collect TSV results, and plot throughput

## Notes
- Output down-conversion stores only the real component; adjust as needed for your downstream format.
- Copy time uses host-to-device transfers; compute time includes device-side conversions plus cuFFT.
- For maximum PCIe bandwidth, keep `--pinned` (default) and choose larger batches.
- Throughput is reported as `total_samples / total_time`; one FFT of size N counts as N samples.

## Python sweep helper
- Requirements: Python 3 and `matplotlib` (`pip install matplotlib`).
- What it runs by default: p = 10..22 with `-i 16`, `-n 2^(36-p)`, and `-b 2^(28-p)` so that batch sizes shrink with larger FFTs while keeping `n` a multiple of `b`.
- Run and plot: `python fft_sweep.py --binary ./fft_benchmark --output fft_results.tsv --plot-file fft_results.pdf`
- Plot-only from saved data: `python fft_sweep.py --plot-only --output fft_results.tsv --plot-file fft_results.pdf`
- Outputs:
	- Data TSV: `fft_results.tsv` (columns: p, memory_msps, total_msps, n)
	- Plot: `fft_results.pdf` (or custom path via `--plot-file`)
