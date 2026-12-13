"""Run efficbench_parents.main() on Windows, where '|' cannot appear in file names.

Only the local file name changes ('|' -> '%7C', ':' -> '%3A'); the run choice, the download set and
every check in main() are the script's own.

Overrides: `efficbench_parents.download` and `efficbench_parents.read_run` are replaced by this
module's versions (same files, Windows-legal local names; downloads in parallel).
Inputs: public leaderboard details from the Hugging Face Hub (downloads, no token).
Writes: what `scripts/irt/efficbench_parents.py` writes (`data/raw/leaderboard_old_mmlu/` and
`data/processed/efficbench_mmlu_parents/`), which the extended pair run reads.

    uv run --group matrix python scripts/irt/pairs/fetch_parents_windows.py
"""

import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/irt
import efficbench_parents as ep  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_url  # noqa: E402
from huggingface_hub.errors import HfHubHTTPError  # noqa: E402

SAFE = "%7C"


def safe(path):
    """Windows-legal local path: '|' -> '%7C', ':' -> '%3A' (older runs have ':' in names)."""
    return path.replace("|", SAFE).replace(":", "%3A")


def download(api, model):
    repo = "open-llm-leaderboard-old/details_" + model.replace("/", "__")
    for attempt in range(10):
        try:
            info = api.dataset_info(repo, token=False, files_metadata=True)
            break
        except HfHubHTTPError as error:
            if "429" not in str(error) or attempt == 9:
                raise
            time.sleep(60)
    paths = ep.pick_run([(s.rfilename, s.size) for s in info.siblings])
    if not paths:
        raise ValueError(f"{model} has no full MMLU run")
    folder = ep.RAW / model.replace("/", "__")

    def fetch(path):
        local = folder / safe(path)
        if local.exists():
            return
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(local.name + ".part")
        url = hf_hub_url(repo, path, repo_type="dataset")
        for attempt in range(10):
            try:
                with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as f:
                    shutil.copyfileobj(response, f)
                break
            except urllib.error.HTTPError as error:
                if error.code != 429 or attempt == 9:
                    raise
                time.sleep(60)
        part.replace(local)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, paths))
    print(f"downloaded {model}", flush=True)
    return folder / safe(paths[0].split("/")[0])


def read_run(folder, subjects):
    """ep.read_run with the file-name mapping undone."""
    answers, questions = [], []
    files = {
        f.name.replace(SAFE, "|").split("hendrycksTest-")[1].split("|")[0]: f
        for f in folder.iterdir()
        if f.suffix == ".parquet"
    }
    for subject in subjects:
        file = pq.ParquetFile(files[subject])
        columns = [c for c in ("acc", "metrics", "example") if c in file.schema_arrow.names]
        for row in file.read(columns=columns).to_pylist():
            answers.append(row["acc"] if "acc" in row else row["metrics"]["acc"])
            questions.append(row["example"])
    return np.array(answers, dtype=float), questions


ep.download = download
ep.read_run = read_run
ep.main()
