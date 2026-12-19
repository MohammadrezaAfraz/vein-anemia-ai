#!/usr/bin/env bash
# Start backend and frontend for vein-anemia-ai
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "Starting backend on http://localhost:8000 ..."
python scripts/start_backend.py &
BACKEND_PID=$!

echo "Waiting 3s for backend to initialize..."
sleep 3

echo "Starting frontend on http://localhost:8501 ..."
python scripts/start_frontend.py &
FRONTEND_PID=$!

echo "----------------------------------------"
echo "Backend:  http://localhost:8000"
echo "Frontend: http://localhost:8501"
echo "----------------------------------------"
echo "Press Ctrl+C to stop both services."

wait $BACKEND_PID $FRONTEND_PID