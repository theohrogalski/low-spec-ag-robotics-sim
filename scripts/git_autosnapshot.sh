#!/usr/bin/env bash
# Periodic WIP snapshot commits while agent teams work (integrator-owned).
# Usage: scripts/git_autosnapshot.sh [interval_s=1800] [max_iterations=20]
set -u
cd "$(dirname "$0")/.."
interval=${1:-1800}; max=${2:-20}
for ((i=1; i<=max; i++)); do
  sleep "$interval"
  [ "$(git branch --show-current)" = "dev" ] || { echo "not on dev, skipping"; continue; }
  [ -e .git/index.lock ] && { echo "index locked, skipping"; continue; }
  if [ -n "$(git status --porcelain)" ]; then
    git add -A && git commit -q -m "WIP auto-snapshot $(date -Is)

Automatic checkpoint of in-progress team work (see docs/worklog/).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && echo "$(date -Is) committed $(git rev-parse --short HEAD)"
  fi
done
