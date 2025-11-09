# QuantumVirtualLayer (QVL) - Virtual Quantum Logic

## Project Overview

QuantumVirtualLayer (QVL) is a software-based virtual processing layer inspired by quantum computing principles. It simulates the evaluation of multiple computational paths simultaneously using classical hardware, aiming to potentially surpass traditional CPU and GPU performance for specific complex tasks.

The core concept is Virtual Quantum Logic (VQL), which models quantum superposition and entanglement via quantum circuits simulated on classical computers.

## Benchmark Problem

We benchmark VQL against CPU and GPU baselines using the N-Queens problem - a classic NP-hard constraint satisfaction problem. The goal is to find all solutions for placing N queens on an N×N chessboard without any two queens threatening each other.

We test with computationally expensive values: N=12, N=14, N=16.

## Architecture

The project implements three solvers:

1. **CPU Baseline**: Optimized recursive backtracking algorithm in Python.
2. **GPU Baseline**: Massively parallel implementation using Numba CUDA.
3. **VQL Solver**: Quantum circuit simulation using Google Cirq, modeling the problem as a quantum oracle that amplifies correct solutions.

## Setup Instructions

1. **Prerequisites**:
   - Python 3.8+
   - CUDA-compatible GPU (for GPU solver, optional)

2. **Installation**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Initialize Database**:
   ```bash
   python database/init_db.py
   ```

4. **Run Benchmarks**:
   ```bash
   python benchmarks/run_benchmarks.py
   ```
   This will run all solvers for N=12, 14, 16 and store results in DuckDB.

5. **View Dashboard**:
   Open `visualization/benchmark_dashboard.html` in a web browser to view interactive charts and results table.

## Project Structure

- `solvers/`: Contains the three solver implementations
- `database/`: Database initialization and schema
- `benchmarks/`: Benchmarking scripts
- `visualization/`: HTML dashboard
- `scripts/`: Automation scripts

## Results

The benchmarking framework measures execution time and solution count for each solver. The VQL approach hypothesizes more efficient exploration of solution space for high N values.