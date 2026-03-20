#!/usr/bin/env bash
set -euo pipefail

OPEN_CODE_PORT="${1:-4096}"

echo "Starting OpenCode headless server on port ${OPEN_CODE_PORT} ..."
opencode serve --port "${OPEN_CODE_PORT}" >/dev/null 2>&1 &

echo "Initializing Ray and running one ingest pass ..."
python -m research_lab.cli ingest --limit 25

echo "Ready. Run: python -m research_lab.cli iterate"
