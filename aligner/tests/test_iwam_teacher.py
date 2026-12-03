"""The released weights, converted by tools/make_iwam_teacher.py, load into I-WAM's own adapter class unchanged."""
import importlib.util
import json
from pathlib import Path
import sys

import torch

from offline_progress_aligner.model import RelationTemporalAdapter

ALIGNER = Path(__file__).resolve().parents[1]
REPO = ALIGNER.parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_teacher_matches_released_weights(tmp_path):
    tool = _load(ALIGNER / "tools/make_iwam_teacher.py", "make_iwam_teacher")
    teacher = tool.make_teacher(ALIGNER / "weights/aligner_step008308.safetensors", ALIGNER / "weights/model.json",
                                tmp_path / "source_run", tmp_path / "frozen_alignment")
    assert json.loads((tmp_path / "frozen_alignment/teacher.json").read_text()) == teacher
    assert teacher["frozen"] and not teacher["optimizer_updates_allowed"] and teacher["step"] == 8308
    assert tool.sha256(teacher["checkpoint"]) == teacher["sha256"]

    # what Stage A does with teacher.json (scripts/qc_full_data_cache.py, scripts/export_frozen_rh20t_alignments.py)
    pilot = REPO / "scripts/relation_progress_alignment_pilot.py"
    sys.modules.pop("relation_progress_alignment_pilot", None)
    iwam = _load(pilot, "relation_progress_alignment_pilot")
    cp = torch.load(teacher["checkpoint"], map_location="cpu", weights_only=False)
    assert cp["step"] == teacher["step"]
    theirs = iwam.RelationTemporalAdapter(cp["config"]["hidden_dim"]).eval()
    theirs.load_state_dict(cp["model"], strict=True)

    from safetensors.torch import load_file
    ours = RelationTemporalAdapter(128).eval()
    ours.load_state_dict(load_file(str(ALIGNER / "weights/aligner_step008308.safetensors")), strict=True)

    torch.manual_seed(0)
    pairs = torch.randn(2, 9, 5, 512)
    valid = torch.rand(2, 9, 5) > 0.2
    valid[..., 0] = True
    with torch.no_grad():
        assert torch.equal(theirs(pairs, valid), ours(pairs, valid))
