"""Create the evaluation dataset in LangSmith (cloud or self-hosted via LANGSMITH_ENDPOINT).

uv run python -m site_ops.evals.create_dataset [--name NAME] [--recreate]
"""

import argparse

from site_ops.config import load_settings
from site_ops.evals.dataset import DATASET_DESCRIPTION, DATASET_NAME, build_examples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default=DATASET_NAME)
    p.add_argument("--recreate", action="store_true", help="delete and recreate if it exists")
    args = p.parse_args()
    load_settings()  # loads .env

    from langsmith import Client

    client = Client()
    if client.has_dataset(dataset_name=args.name):
        if not args.recreate:
            print(f"Dataset '{args.name}' already exists. Pass --recreate to rebuild it.")
            return
        client.delete_dataset(dataset_name=args.name)
    dataset = client.create_dataset(args.name, description=DATASET_DESCRIPTION)
    examples = build_examples()
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created dataset '{args.name}' with {len(examples)} examples.")


if __name__ == "__main__":
    main()
