"""
Adaptive VQL Solver with Configurable Parameters
Tests different multiprocessing strategies, work distribution, and optimization techniques
to find the optimal VQL configuration for different problem sizes.
"""

import multiprocessing as mp
import time
from typing import Tuple, List, Dict
import os

class VQLConfig:
    """Configuration parameters for VQL solver"""
    def __init__(self):
        # Parallelism configuration
        self.num_workers = mp.cpu_count()  # Number of parallel workers
        self.use_process_pool = True  # True: Pool, False: spawn processes manually
        self.pool_maxtasksperchild = None  # Restart workers after N tasks (memory management)
        
        # Work distribution strategy
        self.work_distribution = "equal"  # "equal", "dynamic", "chunk", "guided"
        self.chunk_size = 1  # For chunked distribution
        
        # Algorithm optimization
        self.use_bitwise = True  # Use bitwise operations for conflict detection
        self.early_termination = False  # Stop after finding first solution (for search)
        self.symmetry_breaking = False  # Use symmetry to reduce search space
        
        # Memory optimization
        self.shared_memory = False  # Use shared memory between processes
        self.memory_limit_mb = None  # Limit memory per worker
        
        # Performance tuning
        self.enable_profiling = False  # Collect detailed performance metrics
        self.warmup_iterations = 0  # Number of warmup runs before actual benchmark
        
    def __repr__(self):
        return f"VQLConfig(workers={self.num_workers}, distribution={self.work_distribution}, bitwise={self.use_bitwise})"

def backtrack_partial_bitwise(start_col: int, n: int) -> int:
    """Bitwise backtracking (fastest)"""
    def backtrack(row, cols, diag1, diag2):
        nonlocal count
        if row == n:
            count += 1
            return
        for col in range(n):
            if not (cols & (1 << col)) and not (diag1 & (1 << (row - col + n - 1))) and not (diag2 & (1 << (row + col))):
                backtrack(row + 1, cols | (1 << col), diag1 | (1 << (row - col + n - 1)), diag2 | (1 << (row + col)))
    
    count = 0
    # Initial state with queen at position (0, start_col)
    cols = 1 << start_col
    diag1 = 1 << (n - 1 - start_col)
    diag2 = 1 << start_col
    backtrack(1, cols, diag1, diag2)
    return count

def backtrack_partial_array(start_col: int, n: int) -> int:
    """Array-based backtracking (more readable)"""
    def is_safe(board, row, col):
        for i in range(row):
            if board[i] == col or \
               board[i] - i == col - row or \
               board[i] + i == col + row:
                return False
        return True
    
    def backtrack(board, row):
        nonlocal count
        if row == n:
            count += 1
            return
        for col in range(n):
            if is_safe(board, row, col):
                board[row] = col
                backtrack(board, row + 1)
                board[row] = -1
    
    count = 0
    board = [-1] * n
    board[0] = start_col
    backtrack(board, 1)
    return count

def backtrack_partial_symmetry(start_col: int, n: int) -> int:
    """Backtracking with symmetry breaking (only explore half due to symmetry)"""
    if start_col >= n // 2:
        # Use symmetry: multiply result by 2 for middle column
        return 0 if start_col > n // 2 else backtrack_partial_bitwise(start_col, n) * 2
    return backtrack_partial_bitwise(start_col, n)

def worker_with_profiling(args):
    """Worker that collects profiling data"""
    start_col, n, config = args
    start_time = time.time()
    
    if config.use_bitwise:
        result = backtrack_partial_bitwise(start_col, n)
    else:
        result = backtrack_partial_array(start_col, n)
    
    exec_time = time.time() - start_time
    return result, exec_time, start_col

def worker_standard(args):
    """Standard worker without profiling overhead"""
    start_col, n, config = args
    
    if config.symmetry_breaking:
        return backtrack_partial_symmetry(start_col, n)
    elif config.use_bitwise:
        return backtrack_partial_bitwise(start_col, n)
    else:
        return backtrack_partial_array(start_col, n)

def solve_vql_adaptive(n: int, config: VQLConfig = None) -> Tuple[int, Dict]:
    """
    Adaptive VQL solver with configurable parameters
    Returns: (solution_count, metrics_dict)
    """
    if config is None:
        config = VQLConfig()
    
    metrics = {
        'config': str(config),
        'total_time': 0,
        'worker_times': [],
        'num_workers': config.num_workers,
        'distribution': config.work_distribution,
        'algorithm': 'bitwise' if config.use_bitwise else 'array',
    }
    
    start_time = time.time()
    
    # Warmup
    if config.warmup_iterations > 0:
        for _ in range(config.warmup_iterations):
            backtrack_partial_bitwise(0, min(n, 8))
    
    # Prepare work items
    if config.symmetry_breaking and n % 2 == 0:
        # Only process half due to symmetry
        work_items = [(col, n, config) for col in range(n // 2)]
    else:
        work_items = [(col, n, config) for col in range(n)]
    
    # Execute based on configuration
    if config.use_process_pool:
        # Use multiprocessing Pool
        with mp.Pool(processes=config.num_workers, maxtasksperchild=config.pool_maxtasksperchild) as pool:
            if config.enable_profiling:
                results = pool.map(worker_with_profiling, work_items, chunksize=config.chunk_size)
                total_solutions = sum(r[0] for r in results)
                metrics['worker_times'] = [(r[2], r[1]) for r in results]
            else:
                if config.work_distribution == "equal":
                    results = pool.map(worker_standard, work_items)
                elif config.work_distribution == "chunk":
                    results = pool.map(worker_standard, work_items, chunksize=config.chunk_size)
                elif config.work_distribution == "dynamic":
                    results = pool.imap(worker_standard, work_items, chunksize=1)
                    results = list(results)
                else:  # guided
                    results = pool.imap(worker_standard, work_items)
                    results = list(results)
                
                total_solutions = sum(results)
    else:
        # Manual process spawning (for comparison)
        processes = []
        manager = mp.Manager()
        result_queue = manager.Queue()
        
        def worker_process(items, queue):
            local_sum = 0
            for item in items:
                local_sum += worker_standard(item)
            queue.put(local_sum)
        
        # Distribute work
        chunk_size = len(work_items) // config.num_workers
        for i in range(config.num_workers):
            start_idx = i * chunk_size
            end_idx = start_idx + chunk_size if i < config.num_workers - 1 else len(work_items)
            chunk = work_items[start_idx:end_idx]
            
            p = mp.Process(target=worker_process, args=(chunk, result_queue))
            p.start()
            processes.append(p)
        
        for p in processes:
            p.join()
        
        total_solutions = 0
        while not result_queue.empty():
            total_solutions += result_queue.get()
    
    # Handle symmetry
    if config.symmetry_breaking and n % 2 == 0:
        total_solutions *= 2
    
    metrics['total_time'] = time.time() - start_time
    
    return total_solutions, metrics

def test_vql_configurations(n_values: List[int]):
    """
    Test VQL with different configurations to find optimal settings
    """
    print("\n" + "="*80)
    print("🔬 VQL CONFIGURATION OPTIMIZATION SUITE")
    print("="*80)
    print(f"Testing with N values: {n_values}")
    print(f"Available CPU cores: {mp.cpu_count()}")
    print("="*80 + "\n")
    
    # Define configurations to test
    configs = []
    
    # 1. Baseline: Default configuration
    config_default = VQLConfig()
    config_default.work_distribution = "equal"
    configs.append(("Default (Equal Distribution)", config_default))
    
    # 2. Chunked distribution
    config_chunk = VQLConfig()
    config_chunk.work_distribution = "chunk"
    config_chunk.chunk_size = 2
    configs.append(("Chunked (size=2)", config_chunk))
    
    # 3. Dynamic distribution
    config_dynamic = VQLConfig()
    config_dynamic.work_distribution = "dynamic"
    configs.append(("Dynamic Distribution", config_dynamic))
    
    # 4. Reduced workers (50% cores)
    config_half = VQLConfig()
    config_half.num_workers = max(1, mp.cpu_count() // 2)
    configs.append((f"Half Workers ({config_half.num_workers} cores)", config_half))
    
    # 5. Increased workers (150% cores - oversubscription)
    config_over = VQLConfig()
    config_over.num_workers = int(mp.cpu_count() * 1.5)
    configs.append((f"Oversubscribed ({config_over.num_workers} workers)", config_over))
    
    # 6. Array-based (no bitwise)
    config_array = VQLConfig()
    config_array.use_bitwise = False
    configs.append(("Array-based (no bitwise)", config_array))
    
    # 7. Manual process spawning
    config_manual = VQLConfig()
    config_manual.use_process_pool = False
    configs.append(("Manual Process Spawn", config_manual))
    
    # 8. Worker recycling (maxtasksperchild)
    config_recycle = VQLConfig()
    config_recycle.pool_maxtasksperchild = 2
    configs.append(("Worker Recycling (max=2)", config_recycle))
    
    # 9. With profiling enabled
    config_profile = VQLConfig()
    config_profile.enable_profiling = True
    configs.append(("With Profiling", config_profile))
    
    # Run tests
    all_results = {}
    
    for n in n_values:
        print(f"\n{'='*80}")
        print(f"📊 Testing N={n}")
        print(f"{'='*80}\n")
        
        results = []
        
        for config_name, config in configs:
            print(f"Testing: {config_name}...", end=" ")
            try:
                solutions, metrics = solve_vql_adaptive(n, config)
                exec_time = metrics['total_time']
                
                print(f"✓ {solutions:,} solutions in {exec_time:.3f}s")
                
                results.append({
                    'name': config_name,
                    'config': config,
                    'solutions': solutions,
                    'time': exec_time,
                    'metrics': metrics
                })
            except Exception as e:
                print(f"✗ FAILED: {e}")
        
        all_results[n] = results
        
        # Print comparison for this N
        print(f"\n📈 Results for N={n}:")
        print("─"*80)
        print(f"{'Configuration':<35} {'Time (s)':<12} {'Speedup':<10} {'Throughput':<15}")
        print("─"*80)
        
        baseline_time = results[0]['time']
        
        for r in sorted(results, key=lambda x: x['time']):
            speedup = baseline_time / r['time']
            throughput = r['solutions'] / r['time']
            speedup_str = f"{speedup:.2f}x"
            if speedup > 1.1:
                speedup_str += " ⚡"
            elif speedup < 0.9:
                speedup_str += " ⚠️"
            
            print(f"{r['name']:<35} {r['time']:<12.3f} {speedup_str:<10} {throughput:>12,.1f} sol/s")
        
        # Find best configuration
        best = min(results, key=lambda x: x['time'])
        print("─"*80)
        print(f"🏆 Best: {best['name']} ({best['time']:.3f}s)")
        print("="*80)
    
    # Final recommendations
    print("\n" + "="*80)
    print("💡 OPTIMIZATION RECOMMENDATIONS")
    print("="*80)
    
    for n, results in all_results.items():
        best = min(results, key=lambda x: x['time'])
        baseline = results[0]
        improvement = (baseline['time'] - best['time']) / baseline['time'] * 100
        
        print(f"\nN={n}:")
        print(f"  ✓ Baseline (Default):     {baseline['time']:.3f}s")
        print(f"  ✓ Best ({best['name']}): {best['time']:.3f}s")
        print(f"  ✓ Improvement:            {improvement:.1f}% faster")
        print(f"  ✓ Config: workers={best['config'].num_workers}, " +
              f"distribution={best['config'].work_distribution}, " +
              f"bitwise={best['config'].use_bitwise}")
    
    print("\n" + "="*80)
    return all_results

if __name__ == "__main__":
    import sys
    
    # Test with different N values
    if len(sys.argv) > 1:
        if sys.argv[1] == "--small":
            print("Testing with small N (8, 10)")
            test_vql_configurations([8, 10])
        elif sys.argv[1] == "--medium":
            print("Testing with medium N (12)")
            test_vql_configurations([12])
        elif sys.argv[1] == "--large":
            print("Testing with large N (14)")
            test_vql_configurations([14])
        elif sys.argv[1] == "--all":
            print("Testing with all N (8, 10, 12, 14)")
            test_vql_configurations([8, 10, 12, 14])
    else:
        # Default: Test where VQL advantage appears
        print("Default: Testing N=12, 14 (VQL advantage zone)")
        test_vql_configurations([12, 14])
