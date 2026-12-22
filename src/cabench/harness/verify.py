"""Verify that the environment matches the pins. Fail loudly on any drift."""

import importlib.util
import json
import random
import subprocess
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from cabench.harness.parsers import get_parser
from cabench.harness.pins import HarnessPin, ModelPin, TaskPin

# Python `random` seed for loading tasks: lm-eval's default, so the leaderboard's too.
TASK_SEED = 0
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json")  # any one will do


class PinMismatch(RuntimeError):
    """Raised when something on disk / installed does not match its pin."""


def check(name: str, actual, expected) -> None:
    """Raise PinMismatch naming `name` if actual != expected."""
    if actual != expected:
        raise PinMismatch(f"{name}: expected {expected!r}, got {actual!r}")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file, read in chunks (the .sif is several GB)."""
    h = sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def local_model_id(model_dir: Path) -> str:
    """40-hex id of a local checkpoint: SHA-256 over every file's relative path and SHA-256.

    It has the shape of a commit, so it is used wherever a model sha is. The scripts that
    write checkpoints record the same id (cabench.ablation.model_id): keep the two in step.
    """
    root = Path(model_dir)
    h = sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(f"{path.relative_to(root).as_posix()}\0{sha256_file(path)}\n".encode())
    return h.hexdigest()[:40]


def verify_local_model(model: ModelPin) -> None:
    """Check `model.path` is a complete model folder whose contents hash to `model.sha`."""
    path = Path(model.path)
    if not path.is_dir():
        raise PinMismatch(f"local checkpoint {path} is not a folder (or isn't readable here)")
    if any(c in str(path) for c in ",="):
        raise PinMismatch(f"local checkpoint {path}: lm-eval can't take a path with ',' or '='")
    if (path / "adapter_config.json").exists():
        # transformers would load the adapter's base model from the Hub at no pinned revision
        raise PinMismatch(f"{path} is a PEFT adapter: merge it into its base model and save that")
    if not (path / "config.json").exists():
        raise PinMismatch(f"{path} has no config.json: is it the model folder itself?")
    if not any((path / name).exists() for name in TOKENIZER_FILES):
        raise PinMismatch(f"{path} has no tokenizer: copy the base model's tokenizer files into it")
    check(f"local checkpoint {path} model id", local_model_id(path), model.sha)


def git(repo: Path, *args: str) -> str:
    """Run `git -C repo <args>` and return stripped stdout. Raise on failure."""
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _norm_url(url: str) -> str:
    return url.strip().removesuffix("/").removesuffix(".git").lower()


def _installed(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def verify_harness(pin: HarnessPin, lm_eval_dir: Path, lockfile: Path, sif: Path) -> None:
    """Check code, packages and container all match `pin`."""
    if not pin.lockfile_sha256:
        raise PinMismatch("lockfile_sha256 is empty, fill it in before running")
    if not pin.apptainer_digest:
        raise PinMismatch("apptainer_digest is empty, fill it in before running")

    lm_eval_dir = Path(lm_eval_dir).resolve()
    check("lm_eval_sha", git(lm_eval_dir, "rev-parse", "HEAD"), pin.lm_eval_sha)
    check("lm_eval working tree", git(lm_eval_dir, "status", "--porcelain"), "")
    check(
        "lm_eval_repo",
        _norm_url(git(lm_eval_dir, "remote", "get-url", "origin")),
        _norm_url(pin.lm_eval_repo),
    )

    spec = importlib.util.find_spec("lm_eval")
    imported_from = Path(spec.origin).resolve() if spec and spec.origin else None
    if imported_from is None or not imported_from.is_relative_to(lm_eval_dir):
        raise PinMismatch(
            f"lm_eval is imported from {imported_from}, not the pinned checkout {lm_eval_dir}"
        )

    installed_vllm = _installed("vllm")
    check("vllm_version", installed_vllm, pin.vllm_version)
    if pin.backend == "hf":
        check("transformers_version", _installed("transformers"), pin.transformers_version)

    check("lockfile_sha256", sha256_file(lockfile), pin.lockfile_sha256)
    check("apptainer_digest", sha256_file(sif), pin.apptainer_digest)


def verify_docs(name: str, task) -> None:
    """Check the documents lm-eval will use are the ones process_docs gives from TASK_SEED.

    A process_docs can be random (GPQA's shuffles the answer options). datasets caches its
    output on disk and reuses it whatever the seed, so a load with another random state,
    such as several GPQA subsets in one lm_eval command, would fix the wrong order for
    every later run.
    """
    if task.config.process_docs is None:
        return
    import datasets

    cached = task.eval_docs  # runs process_docs, or reads its cached output
    caching = datasets.is_caching_enabled()
    datasets.disable_caching()
    try:
        random.seed(TASK_SEED)
        fresh = task.eval_docs
    finally:
        if caching:
            datasets.enable_caching()

    def dump(docs) -> str:  # as text, so that NaN equals NaN
        return json.dumps(list(docs), default=str)

    if dump(cached) != dump(fresh):
        files = ", ".join(f["filename"] for f in getattr(cached, "cache_files", []))
        raise PinMismatch(
            f"{name} documents: the cached ones weren't made with seed {TASK_SEED} "
            f"(e.g. shuffled options). Delete the cache and rerun: {files}"
        )


def verify_task(pin: TaskPin, task_manager) -> None:
    """Check the task lm-eval will actually run matches `pin`."""
    # Loading runs process_docs, and datasets caches the result for simple_evaluate to reuse:
    # seed first, or a random process_docs (see verify_docs) differs from run to run.
    random.seed(TASK_SEED)
    if hasattr(task_manager, "load"):
        task = task_manager.load([pin.name])["tasks"][pin.name]
    else:
        from lm_eval.tasks import get_task_dict

        task = get_task_dict([pin.name], task_manager)[pin.name]
    cfg = task.config
    verify_docs(pin.name, task)

    check(f"{pin.name} yaml_version", str((cfg.metadata or {}).get("version")), pin.yaml_version)
    check(f"{pin.name} dataset_repo", cfg.dataset_path, pin.dataset_repo)
    check(
        f"{pin.name} dataset_sha",
        (cfg.dataset_kwargs or {}).get("revision"),
        pin.dataset_sha,
    )

    if pin.stop:
        until = (cfg.generation_kwargs or {}).get("until", [])
        check(f"{pin.name} stop", tuple(until), pin.stop)

    if pin.parser_version:
        get_parser(pin.name, pin.parser_version)

    if pin.template_path:
        check(
            f"{pin.name} template_sha256",
            sha256_file(Path(pin.template_path)),
            pin.template_sha256,
        )
