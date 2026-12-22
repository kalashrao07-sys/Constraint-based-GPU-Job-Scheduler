#!/bin/bash
# Starts the provider agent and restarts it if it stops.
# Usage: ./start_agent.sh
# Needs ~/.gpusched_agent containing two lines, e.g.
#   SERVER=http://192.168.1.10:5000
#   TOKEN=<provider token from the website: Providers > Register>
set -u

if [ ! -r "$HOME/.gpusched_agent" ]; then
  echo "[start_agent] missing $HOME/.gpusched_agent (needs SERVER= and TOKEN=)" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$HOME/.gpusched_agent"
: "${SERVER:?SERVER is not set in ~/.gpusched_agent}"
: "${TOKEN:?TOKEN is not set in ~/.gpusched_agent}"

cd "$(dirname "$0")" || exit 1
while true; do
  python3 -m e3_runtime.agent --server "$SERVER" --token "$TOKEN" --docker
  echo "[start_agent] agent stopped, restarting in 3 s (Ctrl+C to quit)"
  sleep 3
done
