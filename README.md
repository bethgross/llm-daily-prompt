# llm-daily-prompt

Barebones toolkit for replaying a set of prompts against OpenAI models and storing responses for drift analysis.

## Quick start

1. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`.
2. Install dependencies with `uv sync`.
3. Run `uv run python run_prompts.py`.

Prompts are defined in `prompts.yaml`. Output parquet files are written to the `responses/` subdirectory.
