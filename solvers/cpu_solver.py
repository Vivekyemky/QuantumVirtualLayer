"""
CPU Solver for N-Queens Problem using optimized backtracking with bitmasks.
"""

def solve_n_queens_cpu(n):
    """
    Solves the N-Queens problem using recursive backtracking.
    Returns the number of valid solutions.

    Args:
        n (int): Size of the chessboard (N x N)

    Returns:
        int: Number of solutions found
    """
    def backtrack(row, cols, diag1, diag2):
        nonlocal count
        if row == n:
            count += 1
            return
        for col in range(n):
            if not (cols & (1 << col)) and not (diag1 & (1 << (row - col + n - 1))) and not (diag2 & (1 << (row + col))):
                backtrack(row + 1, cols | (1 << col), diag1 | (1 << (row - col + n - 1)), diag2 | (1 << (row + col)))

    count = 0
    backtrack(0, 0, 0, 0)
    return count