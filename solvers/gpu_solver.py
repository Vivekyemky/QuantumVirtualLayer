"""
GPU Solver for N-Queens Problem using PyTorch CUDA - GPU ONLY.
This version uses ONLY GPU acceleration via PyTorch with optimized PARALLEL processing.
"""

import numpy as np
import concurrent.futures
from functools import partial

# Try to import PyTorch for GPU acceleration
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    raise ImportError("PyTorch not available. Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")

@torch.jit.script
def is_safe_batch(boards, row: int, col: int):
    """
    Check if placing a queen at (row, col) is safe for a batch of boards.
    Fully vectorized GPU operation.
    """
    batch_size = boards.shape[0]
    n = boards.shape[1]
    
    # Check column conflicts for all boards in batch
    col_conflicts = (boards[:, :row] == col).any(dim=1)
    
    # Check diagonal conflicts
    diag_conflicts = torch.zeros(batch_size, dtype=torch.bool, device=boards.device)
    for i in range(row):
        diag_conflicts |= (torch.abs(boards[:, i] - col) == (row - i))
    
    return ~(col_conflicts | diag_conflicts)

def solve_n_queens_gpu_optimized(n, device):
    """
    Optimized GPU-based N-Queens solver using parallel batch processing.
    Processes multiple board states simultaneously on GPU.
    """
    # Start with all possible first queen positions
    # Each will be processed in parallel
    solutions_per_start = torch.zeros(n, dtype=torch.int32, device=device)
    
    for start_col in range(n):
        # Solve for this starting position using GPU
        count = solve_from_start_gpu(n, start_col, device)
        solutions_per_start[start_col] = count
    
    return solutions_per_start.sum().item()

def solve_from_start_gpu(n, start_col, device):
    """
    Solve N-Queens starting from a specific first column using GPU.
    Uses iterative deepening with GPU tensor operations.
    """
    # Initialize: one board with first queen placed
    boards = torch.full((1, n), -1, dtype=torch.int32, device=device)
    boards[0, 0] = start_col
    current_row = 1
    solutions = 0
    
    while current_row > 0:
        if current_row == n:
            # All boards in current batch are solutions
            solutions += boards.shape[0]
            current_row -= 1
            continue
        
        # Expand all current boards by trying all columns in current row
        new_boards_list = []
        
        for col in range(n):
            # Check which boards can place a queen at this column
            safe_mask = is_safe_batch(boards, current_row, col)
            
            if safe_mask.any():
                # Clone safe boards and place queen
                safe_boards = boards[safe_mask].clone()
                safe_boards[:, current_row] = col
                new_boards_list.append(safe_boards)
        
        if new_boards_list:
            # Concatenate all new valid boards
            boards = torch.cat(new_boards_list, dim=0)
            current_row += 1
        else:
            # Backtrack
            current_row -= 1
            if current_row > 0:
                # Reconstruct boards at previous level
                # This is simplified - a full implementation would maintain a stack
                break
    
    return solutions

def solve_n_queens_gpu_simple(n, device):
    """
    GPU implementation with PARALLEL processing for each starting column.
    Uses ThreadPoolExecutor to process multiple branches simultaneously on GPU.
    """
    # Batch size - process this many branches simultaneously on GPU
    batch_size = min(n, 8)  # Process up to 8 branches in parallel
    total_solutions = 0
    
    # Split starting columns into batches
    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        batch_cols = list(range(batch_start, batch_end))
        
        # Process batch in parallel using threads (GPU operations are thread-safe in PyTorch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
            solve_func = partial(solve_single_start_column, n=n, device=device)
            batch_results = list(executor.map(solve_func, batch_cols))
        
        total_solutions += sum(batch_results)
        
        # Free GPU memory periodically
        torch.cuda.empty_cache()
    
    return total_solutions

def solve_single_start_column(start_col, n, device):
    """
    Solve for a single starting column position.
    Thread-safe: Can be called concurrently from multiple threads.
    """
    # Create initial board state on GPU
    board = torch.full((n,), -1, dtype=torch.int32, device=device)
    board[0] = start_col
    
    # Solve recursively with GPU tensors
    count = backtrack_gpu(board, 1, n, device)
    
    return count

def backtrack_gpu(board, row, n, device):
    """
    GPU-based backtracking using PyTorch tensors.
    Board state is maintained on GPU.
    """
    if row == n:
        return 1
    
    count = 0
    board_clone = board.clone()
    
    for col in range(n):
        # Check if safe using GPU operations
        if is_safe_position(board_clone, row, col, n):
            board_clone[row] = col
            count += backtrack_gpu(board_clone, row + 1, n, device)
            board_clone[row] = -1
    
    return count

def is_safe_position(board, row, col, n):
    """
    Check if position is safe using GPU tensor operations.
    """
    # Check column conflicts
    if (board[:row] == col).any():
        return False
    
    # Check diagonal conflicts using vectorized operations
    rows_above = torch.arange(row, device=board.device)
    col_diffs = torch.abs(board[:row] - col)
    row_diffs = row - rows_above
    
    if (col_diffs == row_diffs).any():
        return False
    
    return True

def solve_n_queens_gpu(n):
    """
    Solves the N-Queens problem using ONLY GPU acceleration via PyTorch with PARALLEL processing.
    NO CPU fallback - GPU ONLY.
    
    Uses ThreadPoolExecutor to process multiple starting columns simultaneously on GPU.
    """
    if n <= 0:
        return 0

    # Check if PyTorch and CUDA are available
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed. This solver requires GPU. Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. This solver requires a CUDA-enabled GPU.")
    
    # Use GPU
    device = torch.device('cuda')
    print(f"🚀 Using GPU ONLY (PARALLEL MODE): {torch.cuda.get_device_name(0)}")
    print(f"   CUDA Version: {torch.version.cuda}")
    print(f"   Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"   Processing with parallel GPU branches...")
    
    # Solve using GPU-based approach with parallelism
    result = solve_n_queens_gpu_simple(n, device)
    
    # Clear GPU cache
    torch.cuda.empty_cache()
    
    return result