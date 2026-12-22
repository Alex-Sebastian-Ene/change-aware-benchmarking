"""Where the pair-run scripts in this folder read and write.

`ROOT` is the repository root, found from this file's place (`scripts/irt/pairs/`), so the
scripts run from any working directory. Importing this module also puts `scripts/irt` on the
path (for `efficbench_pairs`, `run_pairs` and `run_experiment`), and sets stdout and stderr to
UTF-8, so the scripts that import it can print a delta sign when their output goes to a file.

The two packages that are not part of efficbench are read from one place each, set by an
environment variable, with a default inside the repository:

- `CABENCH_TESTBED`: the ablation test bed's package (`variants.csv`, `truth.csv`,
  `responses_mmlu.npz`, `responses_mmlu_pro.npz`, ...).
  Default: `<repo>/data/raw/testbed/package`.
- `CABENCH_FINETUNE`: our fine-tune evaluations (`models.csv`, `report/`, `responses_*.npz`).
  Default: `<repo>/data/raw/finetune_evals/finetune_evals`.

`testbed()` and `finetune()` return a package folder, and stop with the variable's name when it
is missing.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAIRS = ROOT / "results/irt/pairs"
if str(ROOT / "scripts/irt") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/irt"))
# A verdict label holds a delta sign; redirected output on Windows defaults to cp1252, which
# can't encode it.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


TESTBED = Path(os.environ.get("CABENCH_TESTBED", ROOT / "data/raw/testbed/package"))
FINETUNE = Path(os.environ.get("CABENCH_FINETUNE", ROOT / "data/raw/finetune_evals/finetune_evals"))


def _require(path, variable, what):
    if not path.is_dir():
        raise SystemExit(
            f"{what} not found at {path}.\n"
            f"Set {variable} to the package folder (see scripts/irt/pairs/locations.py)."
        )
    return path


def testbed():
    """The ablation test bed's package folder; stops if it is missing."""
    return _require(TESTBED, "CABENCH_TESTBED", "The ablation test-bed package")


def finetune():
    """Our fine-tune evaluation package folder; stops if it is missing."""
    return _require(FINETUNE, "CABENCH_FINETUNE", "The fine-tune evaluation package")


MODES = ("extended", "ownruns", "testbed")


def check_mode(mode):
    """`mode` if it is one of MODES; stops otherwise."""
    if mode not in MODES:
        raise SystemExit(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    return mode


def run_folder(mode, suffix=""):
    """`results/irt/pairs/efficbench_mmlu_<mode><suffix>`."""
    return PAIRS / f"efficbench_mmlu_{check_mode(mode)}{suffix}"
