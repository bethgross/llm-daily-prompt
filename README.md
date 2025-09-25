# llm-daily-prompt

Barebones toolkit for replaying a set of prompts against OpenAI models and storing responses for drift analysis.

## Quick start

1. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`.
2. Install dependencies with `uv sync`.
3. Ensure `OPENAI_API_KEY` is exported (e.g., via `.env`).
4. Run `uv run python run_prompts.py` (add `--temperature 0.5` or other parameters if needed).

Each run records the OpenAI model, sampling temperature, API latency (`request_duration_sec`), and the complete response payload in the parquet output.

Prompts are defined in `prompts.yaml`. Output parquet files are written to the `responses/` subdirectory.

## Dagster orchestration

1. Install dependencies with `uv sync` (already done above).
2. Start a local Dagster web server with `uv run dagster dev` and visit `http://127.0.0.1:3000`.
3. Trigger the `prompt_batch_job` from the UI or via CLI: `uv run dagster job execute -f dagster_defs.py -j prompt_batch_job`.

Configuration defaults (prompts path, model, output directory, filename prefix, temperature) can be overridden through the job run configuration in Dagster.
