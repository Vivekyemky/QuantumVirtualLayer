"""
Master benchmarking script to run all solvers for given N values, measure execution time,
validate solution counts, and insert results into the DuckDB database.
"""

import sys
sys.path.append('..')
import os
import time
import duckdb
import threading
from solvers.cpu_solver import solve_n_queens_cpu
from solvers.gpu_solver import solve_n_queens_gpu
from solvers.vql_solver import solve_n_queens_vql
from solvers.vql_gpu_solver import solve_n_queens_vql_gpu

def progress_spinner(stop_event, solver_name):
    """Display a spinner while solver is running."""
    spinner = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
    idx = 0
    start = time.time()
    while not stop_event.is_set():
        elapsed = time.time() - start
        sys.stdout.write(f'\r{spinner[idx % len(spinner)]} {solver_name} running... {elapsed:.1f}s')
        sys.stdout.flush()
        time.sleep(0.1)
        idx += 1
    sys.stdout.write('\r' + ' ' * 60 + '\r')  # Clear the line
    sys.stdout.flush()

def print_bar_chart(results, n):
    """Print a simple ASCII bar chart of execution times."""
    if not results:
        return
    
    print(f"\n📊 Performance Comparison for N={n}:")
    print("─" * 70)
    
    max_time = max(v for v in results.values() if v is not None)
    max_bar_width = 50
    
    for solver, time_ms in results.items():
        if time_ms is None:
            bar = "FAILED"
            print(f"{solver:12} │ {bar}")
        else:
            bar_width = int((time_ms / max_time) * max_bar_width) if max_time > 0 else 0
            bar = '█' * bar_width
            time_str = f"{time_ms:,.2f} ms"
            if time_ms >= 1000:
                time_str = f"{time_ms/1000:.2f}s"
            print(f"{solver:12} │ {bar} {time_str}")
    print("─" * 70)

def print_speedup_table(results, baseline='CPU'):
    """Print speedup comparison table."""
    if baseline not in results or results[baseline] is None:
        return
    
    baseline_time = results[baseline]
    print(f"\n⚡ Speedup vs {baseline}:")
    print("─" * 50)
    print(f"{'Solver':<12} │ {'Time':<12} │ {'Speedup':<10}")
    print("─" * 50)
    
    for solver, time_ms in results.items():
        if time_ms is None:
            speedup = "FAILED"
            time_str = "N/A"
        else:
            speedup_val = baseline_time / time_ms
            speedup = f"{speedup_val:.2f}x"
            if speedup_val < 1:
                speedup += " ⬇️"
            elif speedup_val > 1:
                speedup += " ⬆️"
            
            if time_ms >= 1000:
                time_str = f"{time_ms/1000:.2f}s"
            else:
                time_str = f"{time_ms:.2f}ms"
        
        print(f"{solver:<12} │ {time_str:<12} │ {speedup}")
    print("─" * 50)

def run_benchmarks(n_values, skip_gpu=False):
    """
    Runs benchmarks for the given N values using all solvers.

    Args:
        n_values (list): List of N values to test
        skip_gpu (bool): Skip GPU solvers (they're very slow for recursive backtracking)
    """
    if skip_gpu:
        solvers = {
            'CPU': (solve_n_queens_cpu, 'CPU'),
            'VQL': (solve_n_queens_vql, 'CPU-Multiprocessing'),
        }
        print("⚡ GPU solvers skipped (too slow for N-Queens backtracking)\n")
    else:
        solvers = {
            'CPU': (solve_n_queens_cpu, 'CPU'),
            'GPU': (solve_n_queens_gpu, 'GPU'),
            'VQL': (solve_n_queens_vql, 'CPU-Multiprocessing'),
            'VQL-GPU': (solve_n_queens_vql_gpu, 'GPU-VQL')
        }

    db_path = os.path.join(os.path.dirname(__file__), '..', 'benchmarks.db')
    conn = duckdb.connect(db_path)

    run_id = 1
    for n in n_values:
        print(f"\n{'='*70}")
        print(f"🎯 Testing N={n} (Expected solutions: {get_expected_solutions(n)})")
        print(f"{'='*70}")
        
        results = {}
        time_results = {}
        
        for name, (func, hw) in solvers.items():
            stop_event = None
            spinner_thread = None
            try:
                # Start progress spinner
                stop_event = threading.Event()
                spinner_thread = threading.Thread(target=progress_spinner, args=(stop_event, name))
                spinner_thread.daemon = True
                spinner_thread.start()
                
                start = time.time()
                solutions = func(n)
                end = time.time()
                
                # Stop spinner
                stop_event.set()
                spinner_thread.join()
                
                exec_time_ms = (end - start) * 1000
                results[name] = solutions
                time_results[name] = exec_time_ms

                conn.execute('''
                    INSERT INTO runs VALUES (?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?)
                ''', (run_id, name, n, exec_time_ms, solutions, hw))
                run_id += 1

                # Format time nicely
                if exec_time_ms >= 1000:
                    time_str = f"{exec_time_ms/1000:.2f}s"
                else:
                    time_str = f"{exec_time_ms:.2f}ms"
                
                print(f"✓ {name:12} │ {solutions:,} solutions │ {time_str}")
            
            except Exception as e:
                if stop_event:
                    stop_event.set()
                if spinner_thread:
                    spinner_thread.join()
                print(f"✗ {name:12} │ FAILED: {e}")
                results[name] = None
                time_results[name] = None

        # Validate that all solvers found the same number of solutions
        valid_results = {k: v for k, v in results.items() if v is not None}
        if valid_results:
            solution_counts = list(valid_results.values())
            if not all(count == solution_counts[0] for count in solution_counts):
                print(f"\n⚠ Warning: Inconsistent solution counts for N={n}: {valid_results}")
            else:
                print(f"\n✓ All working solvers agree on {solution_counts[0]:,} solutions")
        
        # Show visual performance comparison
        print_bar_chart(time_results, n)
        print_speedup_table(time_results)

    conn.close()
    print(f"\n{'='*70}")
    print("🎉 Benchmark complete! Results saved to benchmarks.db")
    print(f"{'='*70}\n")

def get_expected_solutions(n):
    """Returns expected solution count for known N values."""
    known_solutions = {
        4: 2,
        5: 10,
        6: 4,
        7: 40,
        8: 92,
        9: 352,
        10: 724,
        11: 2680,
        12: 14200,
        13: 73712,
        14: 365596,
        15: 2279184,
        16: 14772512
    }
    return known_solutions.get(n, "Unknown")

if __name__ == "__main__":
    # Test CPU vs VQL (skip slow GPU solvers for large N)
    print("\n" + "="*70)
    print("🚀 QuantumVirtualLayer Benchmark Suite")
    print("="*70)
    print("📊 Comparing CPU vs VQL-CPU multiprocessing")
    print("💡 Testing N=14 to show VQL multiprocessing speedup")
    print("⚡ GPU solvers skipped (recursive backtracking is too slow)")
    print("="*70 + "\n")
    
    run_benchmarks([14], skip_gpu=True)