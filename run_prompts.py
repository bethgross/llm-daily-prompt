#!/usr/bin/env python3
"""Send a batch of prompts to OpenAI and persist responses for drift analysis."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import pandas as pd
import yaml
from dotenv import load_dotenv
from openai import OpenAI
from openai import OpenAIError

DEFAULT_PROMPTS_PATH = Path("prompts.yaml")
DEFAULT_OUTPUT_DIR = Path("responses")
DEFAULT_MODEL = "gpt-4.1"
DEFAULT_TEMPERATURE = 0.7


@dataclass
class PromptBatchResult:
    output_path: Path
    row_count: int
    dataframe: pd.DataFrame


def load_prompts(path: Path) -> List[str]:
    data = yaml.safe_load(path.read_text())
    if isinstance(data, dict) and "prompts" in data:
        prompts = data["prompts"]
    elif isinstance(data, list):
        prompts = data
    else:
        raise ValueError(f"Unsupported prompt file structure in {path}")

    if not isinstance(prompts, list) or not all(isinstance(item, str) for item in prompts):
        raise ValueError("Prompts must be a list of strings")
    return prompts


def collect_response(
    client: OpenAI, model: str, prompt: str, temperature: float
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "temperature": temperature,
        "requested_at": dt.datetime.now(dt.UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    started = time.perf_counter()
    try:
        response = client.responses.create(
            model=model,
            input=prompt,
            temperature=temperature,
        )
    except OpenAIError as exc:  # capture API issues without stopping the run
        row["request_duration_sec"] = time.perf_counter() - started
        row["error"] = str(exc)
        return row

    row["request_duration_sec"] = time.perf_counter() - started
    row["response_id"] = response.id
    row["response_text"] = response.output_text
    row["usage"] = response.usage.model_dump() if response.usage else None
    row["raw_response"] = json.dumps(response.model_dump(), default=str)
    return row


def build_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records)
    df.insert(
        0,
        "batch_timestamp",
        dt.datetime.now(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
    )
    return df


def run_prompt_batch(
    prompts_path: Union[str, Path] = DEFAULT_PROMPTS_PATH,
    model: str = DEFAULT_MODEL,
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    filename_prefix: str = "responses",
    temperature: float = DEFAULT_TEMPERATURE,
) -> PromptBatchResult:
    prompts_path = Path(prompts_path).expanduser().resolve()
    if not prompts_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompts_path}")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_prompts(prompts_path)
    if not prompts:
        raise ValueError("No prompts found to process")

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

    client = OpenAI(api_key=api_key)

    records = [
        collect_response(client, model, prompt, temperature=temperature)
        for prompt in prompts
    ]
    df = build_dataframe(records)

    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{filename_prefix}_{timestamp}.parquet"
    df.to_parquet(output_path, index=False)

    return PromptBatchResult(output_path=output_path, row_count=len(df), dataframe=df)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch prompts against OpenAI models")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_PROMPTS_PATH,
        help="Path to the prompts YAML file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Target OpenAI model identifier",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling temperature passed to the OpenAI Responses API",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write timestamped parquet output",
    )
    parser.add_argument(
        "--filename-prefix",
        type=str,
        default="responses",
        help="Prefix used for the parquet filename",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_prompt_batch(
        prompts_path=args.prompts,
        model=args.model,
        output_dir=args.output_dir,
        filename_prefix=args.filename_prefix,
        temperature=args.temperature,
    )

    print(f"Saved {result.row_count} rows to {result.output_path}")


if __name__ == "__main__":
    main()
