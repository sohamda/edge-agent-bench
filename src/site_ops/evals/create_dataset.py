"""Create an evaluation dataset in LangSmith (cloud or self-hosted via LANGSMITH_ENDPOINT).

uv run python -m site_ops.evals.create_dataset [--suite core|mirror] [--name NAME] [--recreate]
"""

import argparse

from site_ops.config import load_settings
from site_ops.evals.dataset import DATASET_DESCRIPTION, DATASET_NAME, build_examples
from site_ops.evals.dataset_mirror import (
    MIRROR_DATASET_DESCRIPTION, MIRROR_DATASET_NAME, build_mirror_examples,
)

SUITES = {
    "core": (DATASET_NAME, DATASET_DESCRIPTION, build_examples),
    "mirror": (MIRROR_DATASET_NAME, MIRROR_DATASET_DESCRIPTION, build_mirror_examples),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=list(SUITES), default="core")
    p.add_argument("--name", help="dataset name (defaults to the suite's name)")
    p.add_argument("--recreate", action="store_true", help="delete and recreate if it exists")
    args = p.parse_args()
    load_settings()  # loads .env
    default_name, description, build = SUITES[args.suite]
    name = args.name or default_name

    from langsmith import Client

    client = Client()
    if client.has_dataset(dataset_name=name):
        if not args.recreate:
            print(f"Dataset '{name}' already exists. Pass --recreate to rebuild it.")
            return
        client.delete_dataset(dataset_name=name)
    dataset = client.create_dataset(name, description=description)
    examples = build()
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created dataset '{name}' with {len(examples)} examples.")


if __name__ == "__main__":
    main()
