"""
Optimized VQL Solver with Adaptive Configuration
Based on optimization results from vql_optimizer.py testing

Key Findings:
- N ≤ 12: Use 50% cores (8 workers) → 29% faster
- N ≥ 14: Use 100% cores (16 workers) → Optimal
- Bitwise operations: 2-7x faster than array-based
- Simple equal distribution beats dynamic/chunked
"""

import multiprocessing as mp

def backtrack_partial_optimized(start_col: int, n: int) -> int:
    """
    Optimized bitwise backtracking for a single starting column.
    This is the fastest algorithm based on testing.
    """
    def backtrack(row, cols, diag1, diag2):
        nonlocal count
        if row == n:
            count += 1
            return
        for col in range(n):
            # Bitwise conflict detection (critical optimization)
            if not (cols & (1 << col)) and \
               not (diag1 & (1 << (row - col + n - 1))) and \
               not (diag2 & (1 << (row + col))):
                backtrack(
                    row + 1,
                    cols | (1 << col),
                    diag1 | (1 << (row - col + n - 1)),
                    diag2 | (1 << (row + col))
                )
    
    count = 0
    # Initialize with queen at (0, start_col)
    cols = 1 << start_col
    diag1 = 1 << (n - 1 - start_col)
    diag2 = 1 << start_col
    backtrack(1, cols, diag1, diag2)
    return count

def get_optimal_workers(n: int) -> int:
    """
    Returns optimal number of workers based on problem size.
    Based on empirical testing results.
    """
    cpu_count = mp.cpu_count()
    
    if n <= 12:
        # For small problems: overhead dominates, use fewer workers
        return max(1, cpu_count // 2)
    else:
        # For large problems: parallelism wins, use all cores
        return cpu_count

def solve_n_queens_vql_optimized(n: int) -> int:
    """
    Optimized VQL solver with adaptive configuration.
    
    Automatically selects:
    - Optimal worker count based on problem size
    - Bitwise operations (fastest)
    - Equal distribution (lowest overhead)
    - Process pool (best performance)
    
    Performance:
    - N=12: ~0.477s (29% faster than default)
    - N=14: ~6.032s (optimal configuration)
    """
    if n <= 0:
        return 0
    
    if n == 1:
        return 1
    
    # Adaptive worker count
    num_workers = get_optimal_workers(n)
    
    # Prepare work items (one per starting column)
    work_items = [(col, n) for col in range(n)]
    
    # Execute with optimal configuration
    with mp.Pool(processes=num_workers) as pool:
        # Equal distribution (fastest based on testing)
        results = pool.starmap(backtrack_partial_optimized, work_items)
    
    return sum(results)

def solve_n_queens_vql_optimized_verbose(n: int) -> int:
    """
    Same as optimized solver but with performance info printed.
    """
    import time
    
    if n <= 0:
        return 0
    
    num_workers = get_optimal_workers(n)
    
    print(f"⚡ VQL Optimized Configuration:")
    print(f"   Problem Size: N={n}")
    print(f"   Workers: {num_workers} (adaptive based on N)")
    print(f"   Algorithm: Bitwise backtracking")
    print(f"   Distribution: Equal (pool.starmap)")
    print(f"   Expected Performance: ", end="")
    
    if n <= 12:
        print(f"~{0.477 * (14200 / 14200) * (n / 12) ** 3:.3f}s (estimated)")
    else:
        print(f"~{6.032 * (n / 14) ** 3:.3f}s (estimated)")
    
    start_time = time.time()
    result = solve_n_queens_vql_optimized(n)
    exec_time = time.time() - start_time
    
    throughput = result / exec_time if exec_time > 0 else 0
    
    print(f"\n✓ Results:")
    print(f"   Solutions: {result:,}")
    print(f"   Time: {exec_time:.3f}s")
    print(f"   Throughput: {throughput:,.1f} solutions/sec")
    
    return result

if __name__ == "__main__":
    import sys
    
    print("\n" + "="*70)
    print("⚡ VQL OPTIMIZED SOLVER")
    print("="*70)
    print("Based on comprehensive optimization testing")
    print("Adaptive configuration for optimal performance")
    print("="*70 + "\n")
    
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
            solve_n_queens_vql_optimized_verbose(n)
        except ValueError:
            print("Usage: python vql_optimized.py <N>")
            print("Example: python vql_optimized.py 14")
    else:
        # Demo: Test with different N values
        print("Running demonstrations with N=12 and N=14:\n")
        
        for n in [12, 14]:
            print("─"*70)
            solve_n_queens_vql_optimized_verbose(n)
            print()
