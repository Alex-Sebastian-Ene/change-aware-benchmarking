"""Run the replays and adaptive_report for Ladders and Built Pro sources

Stops at the first command that fails
Run from the repository root: uv run python scripts/irt/run_estimate_results.py
"""

import subprocess

SELECTIONS = (
    "static random random_picked_random panel_picked_random "
    "random_picked_random_ground_truth panel_picked_random_ground_truth"
)
RUN = "uv run --group irt --group matrix python scripts/irt/"

COMMANDS = [
    # f"{RUN}replay_all.py ladders_pro seeds=1 selections={SELECTIONS.replace(' ', ',')}",
    # f"{RUN}adaptive_report.py ladders_pro {SELECTIONS} save=1",
    # f"{RUN}replay_all.py built_pro_dev seeds=3 selections={SELECTIONS.replace(' ', ',')}",
    # f"{RUN}adaptive_report.py built_pro_dev {SELECTIONS} save=1",
    f"{RUN}replay_all.py ladders_pro_final seeds=1 selections={SELECTIONS.replace(' ', ',')}",
    f"{RUN}adaptive_report.py ladders_pro_final {SELECTIONS} save=1",
    f"{RUN}replay_all.py built_pro_fresh seeds=3 selections={SELECTIONS.replace(' ', ',')}",
    f"{RUN}adaptive_report.py built_pro_fresh {SELECTIONS} save=1",
]

for command in COMMANDS:
    print(f"\n>>> {command}\n", flush=True)
    subprocess.run(command, shell=True, check=True)

print("\nall done")
