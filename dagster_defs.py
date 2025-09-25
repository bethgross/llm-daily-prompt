"""Dagster definitions for running prompt batches."""

from __future__ import annotations

from pathlib import Path

from dagster import Definitions, Field, job, op

from run_prompts import (
    DEFAULT_TEMPERATURE,
    PromptBatchResult,
    run_prompt_batch,
)


CONFIG_SCHEMA = {
    "prompts_path": Field(str, default_value="prompts.yaml"),
    "model": Field(str, default_value="gpt-4.1"),
    "output_dir": Field(str, default_value="responses"),
    "filename_prefix": Field(str, default_value="responses"),
    "temperature": Field(float, default_value=DEFAULT_TEMPERATURE),
}


@op(config_schema=CONFIG_SCHEMA)
def run_prompts_op(context) -> str:
    cfg = context.op_config
    result: PromptBatchResult = run_prompt_batch(
        prompts_path=Path(cfg["prompts_path"]),
        model=cfg["model"],
        output_dir=Path(cfg["output_dir"]),
        filename_prefix=cfg["filename_prefix"],
        temperature=cfg["temperature"],
    )
    context.log.info(
        "Saved %s rows to %s",
        result.row_count,
        result.output_path,
    )
    return str(result.output_path)


@job
def prompt_batch_job():
    run_prompts_op()


defs = Definitions(jobs=[prompt_batch_job])
