# Multi-Agent System Prototype

## Overview
This repository contains a minimal multi-agent prototype with:
- Coordinator (task planner and router)
- ResearchAgent (mock search)
- AnalysisAgent (comparisons, lightweight analysis)
- MemoryAgent (structured memory + vector similarity)

## Running Locally
```bash
python multi_agent_system.py
```

Outputs will be written to the `outputs/` folder.

## Docker Usage
```bash
docker build -t multiagent-app .
docker run --rm -v $(pwd)/outputs:/app/outputs multiagent-app
```

## Files
- `multi_agent_system.py` — main prototype
- `Dockerfile` — container build
- `outputs/` — test run results
