#!/bin/bash
# Usage: ./start_agent.sh   (reads ~/.gpusched_agent for SERVER and TOKEN)
source ~/.gpusched_agent
cd "$(dirname "$0")"
while true; do
  python3 -m e3_runtime.agent --server "$SERVER" --token "$TOKEN" --docker
  echo "[start_agent] agent stopped, restarting in 3 s (Ctrl+C to quit)"; sleep 3
done