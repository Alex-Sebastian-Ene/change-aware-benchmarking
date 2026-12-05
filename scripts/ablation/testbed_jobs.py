"""Split a test-bed config's scoring into Slurm jobs, one line per job (no GPU needed).

    python scripts/ablation/testbed_jobs.py --config configs/ablation/testbed.yaml \
        --out /scratch/$USER/testbed/results

prints tab-separated lines: job name, time limit, memory, account, partitions and the
arguments of testbed_score.py. The config's `jobs` section sizes them per base (from a pilot):
`ladders_per_job`, `time` and `mem`, and `mem_by_kind` for kinds that need more (noise ladders
keep a copy of every weight matrix they perturb; targeted ones read the unit rankings). Each
job takes ladders of one base and kind, in plan order; the first job of each base also scores
the base model. `accounts` spreads the
jobs over accounts and partitions in proportion to the GPUs each lets one user hold at once.
--kinds limits the jobs to some kinds of ladder (e.g. to add a kind to a run later; a base
model already scored is skipped). Submit them with scripts/ablation/README.md's loop around
scripts/finetune/eval_jobs.sh.
"""

import argparse
from pathlib import Path

import yaml

from cabench.testbed import KINDS, plan_ladders

SHORT = {"random_neuron": "rn", "random_head": "rh", "targeted_neuron": "tg",
         "band_neuron": "band", "noise": "noise"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", required=True, help="results folder for testbed_score.py")
    p.add_argument("--sets", default="mmlu_pro,mmlu")
    p.add_argument("--kinds", default=",".join(KINDS), help="comma-separated kinds of ladder")
    a = p.parse_args()

    config = yaml.safe_load(a.config.read_text())
    kinds = set(a.kinds.split(","))
    ladders = [lad for lad in plan_ladders(config) if lad.kind in kinds]
    accounts = config.get("accounts") or [{"account": "student", "partitions": "l4,scavenger_l4",
                                           "gpus": 1}]
    slots = [acc for acc in accounts for _ in range(acc["gpus"])]
    jobs = []
    for base, size in config["jobs"].items():
        mine = [lad for lad in ladders if lad.base == base]
        base_kinds = list(dict.fromkeys(lad.kind for lad in mine))
        for kind in base_kinds:
            of_kind = [lad for lad in mine if lad.kind == kind]
            step = size["ladders_per_job"]
            for start in range(0, len(of_kind), step):
                chunk = of_kind[start:start + step]
                args = [f"--config {a.config.as_posix()}", f"--base {base}", f"--sets {a.sets}",
                        f"--out {a.out}", "--ladders " + ",".join(lad.name for lad in chunk)]
                if not any(j["base"] == base for j in jobs):
                    args.append("--include-base")
                mem = size.get("mem_by_kind", {}).get(kind, size["mem"])
                short = base.split("-")[-1]
                jobs.append({"base": base, "name": f"tb-{short}-{SHORT[kind]}-"
                             f"{start // step + 1}", "time": size["time"], "mem": mem,
                             "args": " ".join(args)})
    for k, job in enumerate(jobs):
        acc = slots[k % len(slots)]
        print("\t".join([job["name"], job["time"], job["mem"], acc["account"],
                         acc["partitions"], job["args"]]))


if __name__ == "__main__":
    main()
