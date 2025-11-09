"""
Comprehensive Benchmark Suite for CPU, GPU, and Virtual QPU
Testing paradigm-specific strengths across different computational models.
"""

import sys
sys.path.append('..')
import os
import time
import duckdb
import threading
import psutil
import torch
from solvers.cpu_solver import solve_n_queens_cpu
from solvers.gpu_solver import solve_n_queens_gpu
from solvers.vql_solver import solve_n_queens_vql
from solvers.vql_gpu_solver import solve_n_queens_vql_gpu

class BenchmarkMetrics:
    """Store comprehensive benchmark metrics"""
    def __init__(self):
        self.solver_name = ""
        self.problem_size = 0
        self.execution_time_ms = 0
        self.solutions_found = 0
        self.hardware_type = ""
        
        # Performance metrics
        self.throughput_ops_per_sec = 0  # Operations/second
        self.latency_ms = 0  # Single operation latency
        self.memory_peak_mb = 0  # Peak memory usage
        self.cpu_utilization_percent = 0  # CPU usage
        self.power_efficiency = 0  # Solutions per watt-second (estimated)
        
        # Scaling metrics
        self.parallel_efficiency = 0  # How well it uses available cores/threads
        self.speedup_vs_baseline = 0  # Speedup compared to single-threaded
        
        # Domain-specific
        self.branching_factor = 0  # For CPU: how much branching
        self.parallelism_degree = 0  # For GPU/VQL: parallel tasks
        
def monitor_resources(stop_event, metrics):
    """Monitor CPU and memory usage during execution"""
    process = psutil.Process()
    max_memory = 0
    cpu_samples = []
    
    while not stop_event.is_set():
        try:
            mem_mb = process.memory_info().rss / 1024 / 1024
            max_memory = max(max_memory, mem_mb)
            cpu_percent = process.cpu_percent(interval=0.1)
            cpu_samples.append(cpu_percent)
        except:
            pass
        time.sleep(0.1)
    
    metrics.memory_peak_mb = max_memory
    metrics.cpu_utilization_percent = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0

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
    sys.stdout.write('\r' + ' ' * 60 + '\r')
    sys.stdout.flush()

def run_comprehensive_benchmark(solver_func, solver_name, hardware_type, n, baseline_time=None):
    """
    Run a comprehensive benchmark with full metrics collection
    """
    metrics = BenchmarkMetrics()
    metrics.solver_name = solver_name
    metrics.problem_size = n
    metrics.hardware_type = hardware_type
    
    # Start resource monitoring
    stop_monitor = threading.Event()
    monitor_thread = threading.Thread(target=monitor_resources, args=(stop_monitor, metrics))
    monitor_thread.daemon = True
    monitor_thread.start()
    
    # Start progress spinner
    stop_spinner = threading.Event()
    spinner_thread = threading.Thread(target=progress_spinner, args=(stop_spinner, solver_name))
    spinner_thread.daemon = True
    spinner_thread.start()
    
    try:
        # Execute benchmark
        start = time.time()
        solutions = solver_func(n)
        end = time.time()
        
        # Stop monitoring
        stop_monitor.set()
        stop_spinner.set()
        monitor_thread.join()
        spinner_thread.join()
        
        # Calculate metrics
        exec_time_ms = (end - start) * 1000
        metrics.execution_time_ms = exec_time_ms
        metrics.solutions_found = solutions
        metrics.latency_ms = exec_time_ms / max(solutions, 1)  # Time per solution
        metrics.throughput_ops_per_sec = (solutions * 1000) / exec_time_ms if exec_time_ms > 0 else 0
        
        # Speedup calculation
        if baseline_time:
            metrics.speedup_vs_baseline = baseline_time / exec_time_ms
        else:
            metrics.speedup_vs_baseline = 1.0
        
        # Parallel efficiency estimation
        cpu_count = psutil.cpu_count(logical=True)
        if "VQL" in solver_name or "GPU" in solver_name:
            # Estimate parallel efficiency based on speedup and available cores
            ideal_speedup = min(cpu_count, n)  # Can't parallelize more than N starting positions
            metrics.parallel_efficiency = (metrics.speedup_vs_baseline / ideal_speedup) * 100
            metrics.parallelism_degree = cpu_count if "VQL" in solver_name else torch.cuda.device_count()
        else:
            metrics.parallel_efficiency = 100.0  # Single-threaded baseline
            metrics.parallelism_degree = 1
        
        # Power efficiency (estimated: solutions per MB-second)
        if metrics.memory_peak_mb > 0 and exec_time_ms > 0:
            metrics.power_efficiency = solutions / (metrics.memory_peak_mb * exec_time_ms / 1000)
        
        return metrics, None
        
    except Exception as e:
        stop_monitor.set()
        stop_spinner.set()
        monitor_thread.join()
        spinner_thread.join()
        return None, str(e)

def print_comprehensive_results(results):
    """Print detailed benchmark results organized by paradigm"""
    
    print("\n" + "="*80)
    print("📊 COMPREHENSIVE BENCHMARK RESULTS")
    print("="*80)
    
    # 1. Core Computational Performance
    print("\n🔧 1. CORE COMPUTATIONAL PERFORMANCE")
    print("─"*80)
    print(f"{'Solver':<15} {'Throughput':<20} {'Latency':<20} {'Time':<15}")
    print(f"{'':15} {'(solutions/sec)':<20} {'(ms/solution)':<20} {'(total)':<15}")
    print("─"*80)
    
    for metrics in results:
        throughput_str = f"{metrics.throughput_ops_per_sec:.2f}"
        latency_str = f"{metrics.latency_ms:.4f}"
        time_str = f"{metrics.execution_time_ms/1000:.2f}s" if metrics.execution_time_ms >= 1000 else f"{metrics.execution_time_ms:.2f}ms"
        print(f"{metrics.solver_name:<15} {throughput_str:<20} {latency_str:<20} {time_str:<15}")
    
    # 2. Scalability & Parallelism
    print("\n⚡ 2. ARCHITECTURE & SCALABILITY")
    print("─"*80)
    print(f"{'Solver':<15} {'Speedup':<15} {'Parallel Eff.':<15} {'Parallelism':<15}")
    print("─"*80)
    
    for metrics in results:
        speedup_str = f"{metrics.speedup_vs_baseline:.2f}x"
        if metrics.speedup_vs_baseline > 1:
            speedup_str += " ⬆️"
        elif metrics.speedup_vs_baseline < 1:
            speedup_str += " ⬇️"
        
        efficiency_str = f"{metrics.parallel_efficiency:.1f}%"
        parallelism_str = f"{metrics.parallelism_degree} cores/GPU"
        
        print(f"{metrics.solver_name:<15} {speedup_str:<15} {efficiency_str:<15} {parallelism_str:<15}")
    
    # 3. Memory & Resources
    print("\n💾 3. MEMORY & RESOURCE UTILIZATION")
    print("─"*80)
    print(f"{'Solver':<15} {'Peak Memory':<15} {'CPU Usage':<15} {'Power Eff.':<20}")
    print(f"{'':15} {'(MB)':<15} {'(avg %)':<15} {'(sol/MB-sec)':<20}")
    print("─"*80)
    
    for metrics in results:
        mem_str = f"{metrics.memory_peak_mb:.2f}"
        cpu_str = f"{metrics.cpu_utilization_percent:.1f}"
        power_str = f"{metrics.power_efficiency:.4f}"
        
        print(f"{metrics.solver_name:<15} {mem_str:<15} {cpu_str:<15} {power_str:<20}")
    
    # 4. Domain-Specific Analysis
    print("\n🎯 4. DOMAIN-SPECIFIC ANALYSIS")
    print("─"*80)
    
    cpu_metrics = [m for m in results if m.hardware_type == "CPU"]
    gpu_metrics = [m for m in results if "GPU" in m.hardware_type]
    vql_metrics = [m for m in results if "VQL" in m.solver_name or "Multiprocessing" in m.hardware_type]
    
    if cpu_metrics:
        m = cpu_metrics[0]
        print(f"CPU Paradigm (Serial Control, Low Latency):")
        print(f"  ✓ Best for: N ≤ 12 (single-threaded, low overhead)")
        print(f"  ✓ Latency: {m.latency_ms:.4f} ms/solution (excellent for small tasks)")
        print(f"  ✓ Branching: Complex recursive backtracking handled efficiently")
    
    if vql_metrics:
        m = vql_metrics[0]
        print(f"\nVQL Paradigm (CPU Multiprocessing):")
        print(f"  ✓ Best for: N ≥ 14 (work > overhead)")
        print(f"  ✓ Speedup: {m.speedup_vs_baseline:.2f}x vs single-threaded")
        print(f"  ✓ Parallel Efficiency: {m.parallel_efficiency:.1f}% ({m.parallelism_degree} cores)")
        print(f"  ✓ Quantum-Inspired: Parallel branch exploration")
    
    if gpu_metrics:
        m = gpu_metrics[0]
        print(f"\nGPU Paradigm (Parallel Throughput):")
        print(f"  ⚠ Current Limitation: Recursive backtracking doesn't parallelize well")
        print(f"  ⚠ High Latency: {m.latency_ms:.4f} ms/solution (kernel overhead)")
        print(f"  💡 Better suited for: Matrix ops, embarrassingly parallel tasks")
    
    # 5. Performance Recommendations
    print("\n💡 5. PERFORMANCE RECOMMENDATIONS")
    print("─"*80)
    
    fastest = min(results, key=lambda m: m.execution_time_ms)
    most_efficient = max(results, key=lambda m: m.parallel_efficiency)
    best_throughput = max(results, key=lambda m: m.throughput_ops_per_sec)
    
    print(f"⚡ Fastest Overall: {fastest.solver_name} ({fastest.execution_time_ms/1000:.2f}s)")
    print(f"🔥 Best Parallel Efficiency: {most_efficient.solver_name} ({most_efficient.parallel_efficiency:.1f}%)")
    print(f"📈 Highest Throughput: {best_throughput.solver_name} ({best_throughput.throughput_ops_per_sec:.2f} sol/sec)")
    
    print("\n" + "="*80)

def run_paradigm_benchmarks(n_values=[8, 12, 14], include_gpu=False):
    """
    Run benchmarks testing each paradigm's strengths
    """
    print("\n" + "="*80)
    print("🚀 PARADIGM-SPECIFIC BENCHMARK SUITE")
    print("="*80)
    print("\nTesting computational paradigms:")
    print("  • CPU: Single-threaded, serial control, low latency")
    print("  • VQL: CPU multiprocessing, parallel exploration")
    if include_gpu:
        print("  • GPU: Massively parallel (limited by recursive algorithm)")
    print("="*80)
    
    solvers = [
        (solve_n_queens_cpu, "CPU", "CPU"),
        (solve_n_queens_vql, "VQL-CPU", "CPU-Multiprocessing"),
    ]
    
    if include_gpu:
        solvers.extend([
            (solve_n_queens_gpu, "GPU", "GPU"),
            (solve_n_queens_vql_gpu, "VQL-GPU", "GPU-VQL"),
        ])
    
    # Initialize database
    db_path = os.path.join(os.path.dirname(__file__), '..', 'benchmarks.db')
    conn = duckdb.connect(db_path)
    
    run_id = 1
    
    for n in n_values:
        print(f"\n{'='*80}")
        print(f"🎯 TESTING N={n} (Expected: {get_expected_solutions(n)} solutions)")
        print(f"{'='*80}\n")
        
        results = []
        baseline_time = None
        
        for solver_func, solver_name, hw_type in solvers:
            print(f"Running {solver_name}...")
            
            metrics, error = run_comprehensive_benchmark(
                solver_func, solver_name, hw_type, n, baseline_time
            )
            
            if metrics:
                # Set baseline time from CPU
                if solver_name == "CPU":
                    baseline_time = metrics.execution_time_ms
                
                results.append(metrics)
                
                # Save to database
                conn.execute('''
                    INSERT INTO runs VALUES (?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?)
                ''', (run_id, solver_name, n, metrics.execution_time_ms, 
                      metrics.solutions_found, hw_type))
                run_id += 1
                
                time_str = f"{metrics.execution_time_ms/1000:.2f}s" if metrics.execution_time_ms >= 1000 else f"{metrics.execution_time_ms:.2f}ms"
                print(f"✓ {solver_name}: {metrics.solutions_found:,} solutions in {time_str}\n")
            else:
                print(f"✗ {solver_name}: FAILED - {error}\n")
        
        # Print comprehensive results for this N
        if results:
            print_comprehensive_results(results)
    
    conn.close()
    print("\n" + "="*80)
    print("🎉 BENCHMARK SUITE COMPLETE")
    print("="*80 + "\n")

def get_expected_solutions(n):
    """Returns expected solution count for known N values."""
    known_solutions = {
        4: 2, 5: 10, 6: 4, 7: 40, 8: 92, 9: 352, 10: 724,
        11: 2680, 12: 14200, 13: 73712, 14: 365596,
        15: 2279184, 16: 14772512
    }
    return known_solutions.get(n, "Unknown")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        test_type = sys.argv[1]
        
        if test_type == "--small":
            print("🔬 Small Problem (N=8): CPU latency advantage")
            run_paradigm_benchmarks([8], include_gpu=False)
        
        elif test_type == "--transition":
            print("⚖️  Transition Zone (N=8, 12, 14): Where VQL takes over")
            run_paradigm_benchmarks([8, 12, 14], include_gpu=False)
        
        elif test_type == "--large":
            print("🚀 Large Problem (N=14): VQL multiprocessing advantage")
            run_paradigm_benchmarks([14], include_gpu=False)
        
        elif test_type == "--scaling":
            print("📈 Scaling Analysis (N=8→14): Show crossover point")
            run_paradigm_benchmarks([8, 10, 12, 14], include_gpu=False)
        
        elif test_type == "--with-gpu":
            print("⚠️  Including GPU solvers (slow for recursive backtracking)")
            run_paradigm_benchmarks([8, 10], include_gpu=True)
        
        else:
            print(f"Unknown option: {test_type}")
            print("\nAvailable options:")
            print("  --small       : N=8 (CPU latency advantage)")
            print("  --transition  : N=8,12,14 (crossover analysis)")
            print("  --large       : N=14 (VQL multiprocessing wins)")
            print("  --scaling     : N=8→14 (complete scaling test)")
            print("  --with-gpu    : Include GPU solvers (N=8,10 only)")
    else:
        # Default: Comprehensive transition analysis
        print("🎯 Default: Transition Analysis (N=8, 12, 14)")
        print("This shows where each paradigm excels\n")
        run_paradigm_benchmarks([8, 12, 14], include_gpu=False)
