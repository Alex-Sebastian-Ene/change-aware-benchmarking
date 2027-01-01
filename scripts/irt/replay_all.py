"""Run replay_tracker.py for several question selections, one after the other

A selection whose results files all exist (rows, _past and _questions) is skipped 
(redo=1 runs it again)

Run: uv run --group irt --group matrix python scripts/irt/replay_all.py <source> [option=value]
Options: seeds=3, selections=all (every selection in question_selection.SELECTIONS, or a
comma-separated list, eg random_picked_vopt, panel_picked_random), redo=0

Writes what replay_tracker.py writes, once per selection
"""

import subprocess
import sys
from pathlib import Path

from replay_tracker import OUT

from cabench.question_selection import SELECTIONS

REPLAY = Path(__file__).with_name("replay_tracker.py")


def main():
    source, *options = sys.argv[1:]
    o = {"seeds": "3", "selections": "all", "redo": "0"}
    for option in options:
        key, value = option.split("=")
        o[key] = value
    names = list(SELECTIONS) if o["selections"] == "all" else o["selections"].split(",")
    for number, name in enumerate(names, start=1):
        done = True
        for end in ("", "_past", "_questions"):
            if not (OUT / f"{source}_{name}{end}.parquet").exists():
                done = False
        if o["redo"] == "0" and done:
            print(f"[{number}/{len(names)}] {name}: already done, skipped")
            continue
        print(f"[{number}/{len(names)}] {name}: running", flush=True)
        command = [sys.executable, str(REPLAY), source, f"selection={name}", f"seeds={o['seeds']}"]
        subprocess.run(command, check=True) # stops here if a run fails
    print("all done")


if __name__ == "__main__":
    main()
