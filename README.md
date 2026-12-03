# Prosper AI

Prosper AI is a personal finance coach that turns budgeting questions and receipt images into structured information, calculates savings targets, and recalls preferences across requests. This repository contains the Python version of my MSAI 633 course project at the University of Maryland.

## How it works

1. A memory agent retrieves or saves confirmed preferences, goals, and commitments in PostgreSQL with pgvector. SQLite stores LangGraph checkpoints.
2. A planner breaks a request into two or three ordered tasks. LangGraph routes them to perception, financial analysis, or research executors. The perception executor validates extracted text and receipt data against Pydantic schemas.
3. The financial and research executors call tools through a local Model Context Protocol (MCP) server for 50/30/20 budgets, monthly savings targets, and web search.
4. A Groq-hosted judge evaluates financial executor outputs. A failed evaluation can trigger one corrective revision. The graph then synthesizes the available results into a final answer.

## Run locally

Use Python 3.12 and PostgreSQL with pgvector. The example below starts a local database with Docker. If you already run PostgreSQL with pgvector, set `PROSPER_DATABASE_URL` to your connection string. The database role must be able to initialize the store tables and vector extension.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env

docker run --name prosper-postgres \
  -e POSTGRES_USER=prosper \
  -e POSTGRES_PASSWORD=prosper_local_dev \
  -e POSTGRES_DB=prosper \
  -p 127.0.0.1:5433:5432 \
  -v prosper-postgres-data:/var/lib/postgresql/data \
  -d pgvector/pgvector:pg17
```

Add your Google AI Studio and Groq API keys to `.env`. Set the Gemini and Groq model IDs there if your account uses different compatible models. The application starts the MCP subprocess automatically.

```bash
python -m prosper_ai 'I earn $4,000 USD per month after tax. Show me a 50/30/20 budget.'
python -m prosper_ai 'I need $6,000 in 12 months and have $1,200 saved. How much per month?'
python -m prosper_ai --receipt path/to/sample-receipt.jpg 'Extract the merchant, line items, and total.'
```

Use the same `--user` value across CLI calls to demonstrate persistent memory. Use synthetic inputs and receipt images for public demos. The app sends prompts and receipt image data to model providers, and the fixed footer mask only covers part of a receipt.

## Evaluation

The 12-case suite covers missing, ambiguous, and contradictory inputs, impossible goals, vague requests, memory, budgeting, savings, and research. Both variants use Reflexion. The improved variant adds an executor prompt that asks for clarification before making affordability claims from uncertain income or incomplete expenses.

| Notebook run | Scored cases | Mean judge score |
| --- | ---: | ---: |
| Baseline | 12/12 | 10.0/10 |
| Improved prompt | 10/12 | 10.0/10 |

Provider errors left improved cases 7 and 9 unscored. The judge missed an unsupported safety claim in a baseline answer and awarded full scores to some responses from failed graph runs. The rubric reached its ceiling, so these scores cannot establish whether the prompt change improved outcomes. The table reports the original notebook results.

```bash
python -m prosper_ai.evaluate --variant baseline --cases 2
python -m prosper_ai.evaluate --variant improved --cases 2
python -m prosper_ai.evaluate --variant improved --summary
```

Omit `--cases` to run all 12 in order. Run case 8 before case 9 to seed the memory lookup. Each variant records graph status separately from judge scores in `.prosper/evaluation/`. The runner reuses saved outputs if judging fails and skips previously scored cases. Use a fresh `--results-dir` for an independent rerun.

## Source files

| File | Purpose |
| --- | --- |
| `prosper_ai/workflow.py` | Planner, executors, routing, and Reflexion |
| `prosper_ai/perception.py`, `prosper_ai/schemas.py` | Receipt and text extraction, typed state and scores |
| `prosper_ai/mcp_server.py` | Budget, savings, and web-search tools |
| `prosper_ai/memory.py`, `prosper_ai/runtime.py` | Memory operations and application setup |
| `prosper_ai/evaluate.py`, `prosper_ai/cases.py`, `prosper_ai/judge.py` | Evaluation runner, test cases, and judge rubric |
