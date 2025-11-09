#!/bin/bash

# Run all: Initialize database, run benchmarks, open dashboard

echo "Initializing database..."
python database/init_db.py

echo "Running benchmarks..."
python benchmarks/run_benchmarks.py

echo "Opening dashboard..."
python -c "import webbrowser, os; webbrowser.open('file://' + os.path.abspath('visualization/benchmark_dashboard.html'))"