"""Turn the released aligner weights into the frozen teacher that I-WAM's Stage A reads.

Writes a PyTorch checkpoint in the layout of the original training run ({"step", "config", "model"}) and a
`teacher.json` next to it. Point the Stage A config key `rh20t_teacher` at that `teacher.json`
(the shipped config expects `output/frozen_alignment/teacher.json` under the runtime root).

Example, run from the I-WAM runtime root:

    python /path/to/I-WAM/aligner/tools/make_iwam_teacher.py \
        --source-run <RH20T relation-feature run> --output output/frozen_alignment

`--source-run` is the RH20T feature-cache folder written by `scripts/rh20t_cache_fast.py`
(`config.json`, `manifest.json`, `features/<pair_id>/`). The weights are not modified.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

ALIGNER = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_teacher(weights, metadata, source_run, output):
    meta = json.loads(Path(metadata).read_text(encoding="utf-8"))
    if sha256(weights) != meta["sha256"]:
        raise ValueError(f"{weights} does not match the SHA-256 recorded in {metadata}")
    state = load_file(str(weights))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"teacher_step{meta['step']:06d}.pt"
    torch.save({"step": meta["step"], "config": {"hidden_dim": meta["hidden_dim"]}, "model": state}, checkpoint)
    teacher = {
        "checkpoint": str(checkpoint),
        "sha256": sha256(checkpoint),
        "step": meta["step"],
        "source_run": str(source_run),
        "frozen": True,
        "optimizer_updates_allowed": False,
        "released_weights_sha256": meta["sha256"],
    }
    (out / "teacher.json").write_text(json.dumps(teacher, indent=2) + "\n", encoding="utf-8")
    return teacher


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(ALIGNER / "weights/aligner_step008308.safetensors"))
    p.add_argument("--metadata", default=str(ALIGNER / "weights/model.json"))
    p.add_argument("--source-run", required=True, help="RH20T feature-cache folder written by scripts/rh20t_cache_fast.py")
    p.add_argument("--output", required=True, help="folder that receives teacher_stepXXXXXX.pt and teacher.json")
    args = p.parse_args()
    teacher = make_teacher(args.weights, args.metadata, args.source_run, args.output)
    print(f"wrote {Path(args.output) / 'teacher.json'} (step {teacher['step']}, checkpoint {teacher['checkpoint']})")


if __name__ == "__main__":
    main()
