"""Check our MMLU-Pro prompts against a logged evaluation of the pinned task, word for word.

Give it the samples file of any run of leaderboard_mmlu_pro_pinned (scripts/run_eval.py
writes <RUN_DIR>/leaderboard_mmlu_pro_pinned/samples.jsonl). Every logged prompt must equal
the one cabench.ablation_scoring builds, or scoring and the pilot ask different questions
from the evaluation.

    python scripts/ablation/check_prompts.py <RUN_DIR>/leaderboard_mmlu_pro_pinned/samples.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from cabench.ablation_scoring import TARGET_DELIMITER, build_context, load_mmlu_pro


def logged_context(arguments) -> tuple[str, str]:
    """(context, first continuation): saved files hold gen_args_0, in-memory ones a list."""
    if isinstance(arguments, dict):
        return arguments["gen_args_0"]["arg_0"], arguments["gen_args_0"]["arg_1"]
    return arguments[0][0], arguments[0][1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("samples", type=Path)
    a = p.parse_args()

    fewshot = load_mmlu_pro("validation").to_dict("records")
    same = total = 0
    first_diff = None
    for line in a.samples.read_text().splitlines():
        s = json.loads(line)
        context, continuation = logged_context(s["arguments"])
        ours = build_context(s["doc"], fewshot)
        total += 1
        if context == ours and continuation == TARGET_DELIMITER + "A":
            same += 1
        elif first_diff is None:
            at = next((i for i, (x, y) in enumerate(zip(context, ours, strict=False)) if x != y),
                      min(len(context), len(ours)))
            first_diff = (s["doc"]["question_id"], at, context[at - 40 : at + 40],
                          ours[at - 40 : at + 40], continuation)
    print(f"{same}/{total} prompts identical")
    if first_diff:
        qid, at, theirs, mine, cont = first_diff
        print(f"first difference: question {qid}, character {at}, continuation {cont!r}")
        print(f"  logged: {theirs!r}\n  ours:   {mine!r}")
    return 0 if total and same == total else 1


if __name__ == "__main__":
    sys.exit(main())
