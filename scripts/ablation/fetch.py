"""Download a base model and MMLU-Pro at their pinned revisions into HF_HOME.

Compute nodes are offline, so run this once per model on the login node, inside the
container (see scripts/ablation/README.md):

    python scripts/ablation/fetch.py --config configs/ablation/qwen2.5-1.5b.yaml
"""

import argparse
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from cabench.ablation_scoring import load_mmlu_pro


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()

    base = yaml.safe_load(a.config.read_text())["base"]
    path = snapshot_download(base["repo"], revision=base["sha"])
    print(f"{base['repo']}@{base['sha'][:12]} -> {path}")
    for split in ("validation", "test"):
        print(f"MMLU-Pro {split}: {len(load_mmlu_pro(split))} questions")


if __name__ == "__main__":
    main()
