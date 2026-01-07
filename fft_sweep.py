#!/usr/bin/env python3
"""Sweep fft_benchmark across p values, store results, and plot throughput."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt

MEM_RE = re.compile(r"Memory throughput:\s*([0-9.+-eE]+)")
TOTAL_RE = re.compile(r"Throughput:\s*([0-9.+-eE]+)")


def run_single(binary: Path, p: int) -> Tuple[int, float, float, int]:
    """Run fft_benchmark for a single p value and parse throughput numbers."""
    n_value = 2 ** (36 - p)
    b_value = 2 ** (28 - p)
    cmd = [str(binary), "-p", str(p), "-b", str(b_value), "-i", "16", "-n", str(n_value)]
    print(f"Running p={p} n={n_value}...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed for p={p}: {proc.stderr or proc.stdout}")
    combined = proc.stdout + proc.stderr
    mem_match = MEM_RE.search(combined)
    total_match = TOTAL_RE.search(combined)
    if not mem_match or not total_match:
        raise RuntimeError(f"Could not parse throughput for p={p}. Output:\n{combined}")
    memory_msps = float(mem_match.group(1))
    total_msps = float(total_match.group(1))
    return p, memory_msps, total_msps, n_value


def run_range(binary: Path, p_start: int, p_end: int) -> List[Tuple[int, float, float, int]]:
    """Run fft_benchmark for p in [p_start, p_end]."""
    results: List[Tuple[int, float, float, int]] = []
    for p in range(p_start, p_end + 1):
        results.append(run_single(binary, p))
    return results


def write_data(path: Path, rows: Iterable[Tuple[int, float, float, int]]) -> None:
    """Write results to a tab-separated text file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("p\tmemory_msps\ttotal_msps\tn\n")
        for p, mem, total, n_val in rows:
            f.write(f"{p}\t{mem:.6f}\t{total:.6f}\t{n_val}\n")
    print(f"Saved data to {path}")


def load_data(path: Path) -> List[Tuple[int, float, float, int]]:
    """Load results from a tab-separated text file."""
    rows: List[Tuple[int, float, float, int]] = []
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        expected = ["p", "memory_msps", "total_msps", "n"]
        if header != expected:
            raise ValueError(f"Unexpected header {header}; expected {expected}")
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            p_val, mem_val, tot_val, n_val = parts
            rows.append((int(p_val), float(mem_val), float(tot_val), int(n_val)))
    return rows


def plot(rows: List[Tuple[int, float, float, int]], output_pdf: Path, show: bool = False) -> None:
    """Plot memory and total throughput vs p."""
    ps = [r[0] for r in rows]
    mems = [r[1] for r in rows]
    totals = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ps, mems, "o-", label="Memory throughput (Msamples/s)")
    ax.plot(ps, totals, "s-", label="Total throughput (Msamples/s)")
    ax.set_xlabel("p (FFT size = $2^p$)")
    ax.set_ylabel("Throughput (MSamples/s)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, dpi=150)
    print(f"Saved plot to {output_pdf}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep fft_benchmark and plot throughput vs p")
    parser.add_argument("--binary", default="./fft_benchmark", type=Path, help="Path to fft_benchmark executable")
    parser.add_argument("--output", default=Path("fft_results.tsv"), type=Path, help="Where to store the TSV data")
    parser.add_argument("--plot-file", default=None, type=Path, help="Optional pdf path; defaults to output with .pdf")
    parser.add_argument("--p-start", type=int, default=10, help="Starting p (inclusive)")
    parser.add_argument("--p-end", type=int, default=22, help="Ending p (inclusive)")
    parser.add_argument("--plot-only", action="store_true", help="Skip runs; just plot existing data file")
    parser.add_argument("--show", action="store_true", help="Show the plot window in addition to saving")
    args = parser.parse_args()

    binary: Path = args.binary
    output: Path = args.output
    plot_file: Path = args.plot_file or output.with_suffix(".pdf")

    if args.plot_only:
        if not output.exists():
            raise SystemExit(f"Data file {output} does not exist; run without --plot-only first.")
        rows = load_data(output)
    else:
        if not binary.exists():
            raise SystemExit(f"Binary {binary} not found. Build fft_benchmark first.")
        rows = run_range(binary, args.p_start, args.p_end)
        write_data(output, rows)

    plot(rows, output_pdf=plot_file, show=args.show)


if __name__ == "__main__":
    main()
