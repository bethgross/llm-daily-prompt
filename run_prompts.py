#!/usr/bin/env python3
"""Send a batch of prompts to OpenAI and persist responses for drift analysis."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
from dotenv import load_dotenv
from openai import OpenAI
from openai import OpenAIError

DEFAULT_PROMPTS_PATH = Path("prompts.yaml")
DEFAULT_OUTPUT_DIR = Path("responses")
DEFAULT_MODEL = "gpt-4.1"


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


def collect_response(client: OpenAI, model: str, prompt: str) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "requested_at": dt.datetime.now(dt.UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    try:
        response = client.responses.create(model=model, input=prompt)
    except OpenAIError as exc:  # capture API issues without stopping the run
        row["error"] = str(exc)
        return row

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

    prompts_path = args.prompts.expanduser().resolve()
    if not prompts_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompts_path}")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_prompts(prompts_path)
    if not prompts:
        raise ValueError("No prompts found to process")

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

    client = OpenAI(api_key=api_key)

    records = [collect_response(client, args.model, prompt) for prompt in prompts]
    df = build_dataframe(records)

    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{args.filename_prefix}_{timestamp}.parquet"
    df.to_parquet(output_path, index=False)

    print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
