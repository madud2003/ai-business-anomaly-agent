#!/bin/bash

# Automatically locate the project directory
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

cd "$PROJECT_DIR" || exit 1

LOG_FILE="$PROJECT_DIR/reports/automation.log"

mkdir -p "$PROJECT_DIR/reports"

echo "====================================" >> "$LOG_FILE"
echo "Pipeline started: $(date)" >> "$LOG_FILE"

"$PROJECT_DIR/venv/bin/python" "$PROJECT_DIR/main.py" >> "$LOG_FILE" 2>&1

EXIT_CODE=$?

echo "Pipeline finished: $(date)" >> "$LOG_FILE"
echo "Exit code: $EXIT_CODE" >> "$LOG_FILE"
echo "====================================" >> "$LOG_FILE"

exit $EXIT_CODE