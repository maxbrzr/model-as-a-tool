"""Build blind incident folders for the dosing diagnosis eval.

Each incident folder holds exactly one dataset named ``plant`` (CSV + meta), so
the agent's tool server sees only that incident: no run names, no other runs
to compare with, no answers. The answer key is written next to the folders.

    uv run python evals/make_incidents.py              # 5 runs x seeds 0-2 -> evals/build/
    uv run python evals/make_incidents.py --seeds 0    # one per run
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _examples():
    spec = importlib.util.spec_from_file_location("make_examples", ROOT / "examples" / "make_examples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(out: Path, seeds: list[int]) -> Path:
    ex = _examples()
    if out.exists():
        shutil.rmtree(out)
    (out / "incidents").mkdir(parents=True)
    cases = [(run, seed) for run in ex.RUNS for seed in seeds]
    random.Random(0).shuffle(cases)
    key = []
    for k, (run, seed) in enumerate(cases):
        inc = f"inc_{k:02d}"
        d = out / "incidents" / inc
        d.mkdir()
        # seed offset keeps the noise different from the example data in ./data
        ex.dosing(run, seed=100 + seed).to_csv(d / "plant.csv", index=False)
        (d / "plant.meta.json").write_text(json.dumps(ex.DOSING_META, indent=1))
        digest = hashlib.sha256((d / "plant.csv").read_bytes()).hexdigest()[:12]
        key.append({"id": inc, "run": run, "seed": seed, "root_cause": ex.RUNS[run], "sha256": digest})
    (out / "answer_key.json").write_text(json.dumps(key, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "evals" / "build")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    out = build(a.out, a.seeds)
    print(f"wrote {len(json.loads((out / 'answer_key.json').read_text()))} incidents to {out}")


if __name__ == "__main__":
    main()
