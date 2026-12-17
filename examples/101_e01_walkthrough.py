"""101-E01 walkthrough: train the toy GPT, inspect it, and build one HTML report.

Usage::

    uv run python examples/101_e01_walkthrough.py --out reports/e01

Runs the five slate-scope stages in order and writes every artifact into ``--out``:

1. ``toy train``  -> model.safetensors, config.json, vocab.json, train_log.jsonl, toy_summary.json
2. ``weights``    -> weights.json
3. ``lens``       -> lens.json
4. ``obs``        -> obs.json
5. ``report``     -> report.html
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

STEPS = 120
SEED = 1337
PROMPT = "def hello():"


def _run(*args: str) -> None:
    cmd = [sys.executable, "-m", "slate_scope.cli", *args]
    print("+ slate-scope " + " ".join(args), flush=True)
    subprocess.run(cmd, check=True)


def run_walkthrough(out: Path) -> Path:
    """Run the full pipeline into ``out`` and return the report path."""
    out.mkdir(parents=True, exist_ok=True)
    _run("toy", "train", "--out-dir", str(out), "--steps", str(STEPS), "--seed", str(SEED))
    _run("weights", str(out), "--stats", "--out", str(out / "weights.json"))
    _run("lens", str(out), "--prompt", PROMPT, "--out", str(out / "lens.json"))
    _run("obs", "--log", str(out / "train_log.jsonl"), "--out", str(out / "obs.json"))
    _run("report", "--run-dir", str(out), "--out", str(out / "report.html"))
    return out / "report.html"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = run_walkthrough(args.out)
    except subprocess.CalledProcessError as exc:
        print(f"walkthrough failed at: {' '.join(exc.cmd[3:])}", file=sys.stderr)
        return exc.returncode or 1
    print(f"Report ready: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
