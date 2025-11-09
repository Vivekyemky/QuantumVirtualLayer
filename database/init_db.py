"""
Initialize the DuckDB database and create the runs table for benchmarking results.
"""

import os
import duckdb

def init_database():
    """
    Initializes the benchmarks.db database and creates the runs table if it doesn't exist.
    """
    db_path = os.path.join(os.path.dirname(__file__), '..', 'benchmarks.db')
    conn = duckdb.connect(db_path)
    conn.execute('DROP TABLE IF EXISTS runs')
    conn.execute('''
        CREATE TABLE runs (
            run_id INTEGER PRIMARY KEY,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            solver_name VARCHAR,
            problem_size_n INTEGER,
            execution_time_ms DOUBLE,
            solutions_found INTEGER,
            hardware_utilized VARCHAR
        )
    ''')
    conn.close()
    print("Database initialized.")

if __name__ == "__main__":
    init_database()