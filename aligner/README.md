# Offline Progress Aligner

Part of [I-WAM](../README.md): the frozen teacher that gives the frame correspondences between paired human and robot videos used in training.

Match frames at similar action progress in a **same-task human/robot video pair**, then filter ambiguous correspondences. The input to this package is each video's cached **512-dimensional interaction tokens**, not raw video pixels.

[Model card](MODEL_CARD.md) · [Feature format](docs/FEATURE_FORMAT.md) · [Training](docs/TRAINING.md) · [Use with I-WAM](#use-with-i-wam)

![Offline progress alignment: shared temporal representations, monotonic matching, and correspondence filtering](assets/overview.png)

*Method overview (offline inference). Videos illustrate the upstream source; this package reads token caches. The shared adapter maps each frame's token set to a unit-norm 128-D embedding. Both complete sequences enter DTW; all three filters must pass before a correspondence is retained. Scene drawings and matrix colors are schematic, and acceptance is not a verified semantic label.*

```mermaid
flowchart LR
  H[Human interaction tokens] --> A[Shared temporal adapter]
  R[Robot interaction tokens] --> A
  A --> E[128-D frame embeddings]
  E --> D[Monotonic DTW in both directions]
  D --> F[Cycle error + cosine + distant-match margin]
  F --> O[Frame/time correspondences and acceptance flags]
```

## What is released

- The trained **step 8308** adapter: **182,657 parameters**, 731,852-byte safetensors file, with SHA-256 metadata.
- The same temporal adapter, DTW inference and filtering used by our frozen offline alignment pipeline.
- CPU inference CLI/API, JSON/CSV export, input validation and tests.
- The original self-supervised objective and a portable reference training entry point.

The adapter was pretrained on H&R (called H2R in our experiments), then adapted on RH20T. Its final-stage sampler visited **6,550 distinct RH20T training pairs**. This is not a claim of training on the entire RH20T corpus. See the [verified coverage and loss definitions](MODEL_CARD.md).

The input tokens are the frozen 512-D RelateAnything pair features that I-WAM computes with `scripts/progress_relation512_cache.py` (config `configs/round20261105/progress_relation512_h2r.json`; the RelateAnything source and checkpoint are external assets, see the [main README](../README.md#required-external-assets)). An arbitrary 512-D vector from another encoder is not a compatible substitute. The released checkpoint records the expected feature-space identity; using a different encoder requires adaptation/retraining. For a software-only smoke test, use the synthetic example below.

## Install

Python 3.10+ is required. No GPU is needed for alignment. From the root of the I-WAM repository:

```bash
cd aligner
python -m pip install -e ".[test]"
python -m pytest -q
```

The small weight file is included in `weights/`; it does not require Git LFS or a separate model download. Install your preferred PyTorch build first if you need to control CPU/CUDA packaging.

## Align and filter

Prepare two NPZ files using the [feature contract](docs/FEATURE_FORMAT.md), then run:

```bash
python -m offline_progress_aligner align --human human.npz --robot robot.npz --weights weights/aligner_step008308.safetensors --output output/alignment.json
```

This writes `alignment.json` and `alignment.csv`. Each robot sample has a matched human sample/frame, optional human timestamp, cosine similarity, round-trip error, distant-candidate margin and an `accepted` flag. JSON also preserves the full path and the indices passing all filters. Timestamps use each video's own clock; the two videos may have different durations or sampling rates.

```python
from offline_progress_aligner import OfflineProgressAligner, TokenSequence

aligner = OfflineProgressAligner.from_checkpoint("weights/aligner_step008308.safetensors")
result = aligner.align(TokenSequence.load("human.npz"), TokenSequence.load("robot.npz"))
accepted_indices = result["accepted_robot_sample_indices"]
```

Default acceptance gates reproduce the existing exporter:

| Check | Threshold |
|---|---:|
| Robot→human→robot round-trip error | ≤ 2 sampled robot frames |
| Matched-frame cosine similarity | ≥ 0.50 |
| Margin over the best distant human candidate | ≥ 0.01 |
| Human neighbors excluded from that competitor search | within 3 sampled human frames |

All gates must pass. When no distant competitor exists, confidence is undefined and the sample is rejected. Thresholds are configurable with `--max-cycle-frames`, `--min-cosine`, `--min-margin` and `--exclude-radius`. These are **heuristic gates, not calibrated correctness probabilities**; their frame units depend on sampling density.

## Try without data

```bash
python examples/synthetic_demo.py --output demo_inputs
python -m offline_progress_aligner align --human demo_inputs/human.npz --robot demo_inputs/robot.npz --weights weights/aligner_step008308.safetensors --output demo_output/alignment.json --allow-feature-mismatch
```

The example produces synthetic random tokens with a known time warp. It checks software operation only, not real human–robot semantic accuracy. `--allow-feature-mismatch` is explicit here because synthetic tokens are outside the trained feature space; the output marks that fact.

## Use with I-WAM

I-WAM's Stage A reads the frozen aligner through `teacher.json` (config key `rh20t_teacher`, by default `output/frozen_alignment/teacher.json` under the runtime root). Build it from the released weights:

```bash
cd "$IWAM_ROOT"
python /path/to/I-WAM/aligner/tools/make_iwam_teacher.py \
    --source-run <RH20T relation-feature run> --output output/frozen_alignment
```

`--source-run` is the RH20T feature-cache folder written by `scripts/rh20t_cache_fast.py` (`config.json`, `manifest.json`, `features/<pair_id>/`). The tool writes `teacher_step008308.pt` in the layout of the original training checkpoint and a `teacher.json` with its SHA-256; the weights are not changed. `scripts/export_frozen_rh20t_alignments.py --teacher output/frozen_alignment/teacher.json` exports the correspondences for all pairs at once; Stage A otherwise labels each pair when it first needs it. `tests/test_iwam_teacher.py` checks that the converted teacher, loaded into I-WAM's own adapter class, gives exactly the same embeddings as the released weights.

## Scope

Both complete sequences are available offline. Although the adapter's convolution uses only preceding samples, the DTW path uses the whole robot sequence. This is **not an online progress predictor**, task recognizer, policy or world model. Supply a same-task pair with comparable start/end stages: endpoint-constrained DTW will produce a path even for unrelated or incomplete videos. Repeated actions, occlusion, omitted steps and bad object regions can still yield incorrect matches. Review held-out semantic events before using the accepted pairs as training labels.

## License and attribution

Original code: [MIT](LICENSE). Released weights: [CC BY-NC 4.0](weights/LICENSE.md), reflecting RH20T's non-commercial model-use condition. Dataset and upstream encoder assets are not redistributed. The training objective uses attributed HOST SmoothDTW code; see [third-party notices](THIRD_PARTY_NOTICES.md). This package is an independent relation-feature adapter, not an official HOST release.
