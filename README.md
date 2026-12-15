<p align="center">
  <img src="assets/iwam_logo.png" height="90" alt="I-WAM">
</p>

<h2 align="center">I-WAM: Data-Efficient In-Context Learning from Human Videos with Supervised Interaction Tokens</h2>

<p align="center">
  Wenzhen Li<sup>1,*</sup> · Haojian Huang<sup>2,3,*</sup> · Chenxu Zhang<sup>4</sup> · Xiaofang Wu<sup>5</sup> ·
  Pingrui Zhang<sup>6</sup> · Yanrui Liu<sup>7</sup> · Li Zhang<sup>8,†</sup> · Dongfu Yin<sup>9,†</sup>
</p>

<p align="center">
  <sup>1</sup>University of Macau · <sup>2</sup>The University of Hong Kong · <sup>3</sup>The Hong Kong University of Science and Technology (GZ) ·
  <sup>4</sup>Imperial College London · <sup>5</sup>Hunan University · <sup>6</sup>Fudan University · <sup>7</sup>Southern University of Science and Technology ·
  <sup>8</sup>The Hong Kong Polytechnic University · <sup>9</sup>Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ)
  <br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author · Project lead: Haojian Huang
</p>

<p align="center">
  <a href="https://primorlee.github.io/I-WAM/"><b>Project Page</b></a> ·
  <a href="https://arxiv.org/abs/2612.21000"><b>arXiv</b></a> ·
  <a href="https://huggingface.co/wenqqqq/I-WAM"><b>Weights</b></a> ·
  <a href="https://huggingface.co/datasets/wenqqqq/I-WAM"><b>Data</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Overview of I-WAM">
</p>

Given a single human RGB demonstration video, **I-WAM** extracts explicitly supervised interaction tokens
(**region**, **state**, and **relation**) to condition a frozen video world action model, enabling closed-loop
robot execution in novel scenes with fixed parameters. Its main training uses only ~4.4K paired human-robot videos.
I-WAM reaches 51.7% success on seven unseen RoboTwin 2.0 tasks and 57.4% average success across ten unseen
real-robot tasks.

## Release plan

- [x] Project page
- [x] [arXiv paper](https://arxiv.org/abs/2612.21000)
- [x] Model and training code, stages A to D (partial release, this repository)
- [x] Offline progress aligner: code and trained weights ([`aligner/`](aligner/))
- [ ] Evaluation code, data preparation and simulated-pair generation
- [ ] I-WAM model weights
- [ ] Data

This is a partial code release: it contains the model, the four training stages and the offline progress aligner,
all in this repository. What is not here yet is listed under [Not included yet](#not-included-yet).

## Method in one paragraph

I-WAM lets a robot follow a single human demonstration video in its own scene, with the model weights fixed at deployment. A shared extractor **Q** reads the demonstration (and, during training, the paired robot video) and produces **supervised interaction tokens**: per-entity *region* tokens (where the hand/gripper and up to five objects are), an *actor state* token (open/closed), and per-pair *relation* tokens (relative position and its change over time). Readout heads supervise each token type during training and are dropped at deployment. In parallel, **progress-selected demonstration frames** (a short window of demonstration RGB around the current task phase, with the human hand masked) provide local visual detail. Both conditions enter a **ControlNet/VACE-style control branch** (copies of Wan blocks with zero-initialised connectors) that injects residuals into a frozen **Wan2.2-TI2V-5B** video world model, which predicts the robot's future from its current observation. An **action head** reads the world model's intermediate features (plus tokens and robot state) and outputs robot actions. Training is **progressive**: the demonstration RGB prompt switches from robot to human video while the hand mask grows, the video loss up-weights hand/gripper-object contact regions, and demonstrations are swapped between recordings so that the model has to use them.

## How the files map to the method

All modules live flat in `scripts/` (they import each other by name), plus the action head in `experiments/frozen_wm_action/` and the offline progress aligner in `aligner/`.

| Component | Files |
|---|---|
| Extractor Q and interaction tokens (region / state / relation) | `scripts/wan5b_vae_token_q.py` (shared Q over frozen Wan VAE latents), `wan5b_q_compact.py`, `wan5b_q_dedicated.py` (dedicated readout routing), `wan5b_q_object_attention.py` (soft cross-view object correspondence), `wan5b_q_canonical_slots.py`, `wan5b_q_dynamic_objects.py`, `wan5b_q_dedicated_contract.py` (token layout), `icl_dedicated_joint.py` (dedicated tokens, readouts, action-flow decoder) |
| Token supervision targets | `wan5b_q_dedicated_targets.py`, `h2r_gripper_labels.py` (state), `h2r_q_native_progress.py`, `wan5b_q_time_supervision.py`, `icl_token_pretrain_loss.py` (objectives: object region, local feature, gripper state, relative position, relative change, demonstration progress) |
| Frozen relation features | `progress_relation512_cache.py` (512-D RelateAnything pair features), `wan5b_relation_rgb.py` (relation stream and RGB stream as two separate control inputs), `qc_token_lora_modules.py`, `qc_cached512_modules.py`, `qc_cached512_data.py` |
| Progress-selected demonstration frames, hand masking | `round_local_rgb.py` (nine tracked demonstration frames; robot-to-human prompt curriculum and actor masking), `host_demo_window.py` (window centering), `wan5b_q_token_progress.py`, `progress_q_data.py`, `qc_frozen_pair_links.py`, `qc_alignment_policy.py`, `export_frozen_rh20t_alignments.py` (frozen offline aligner inference) |
| Control branch on frozen Wan2.2-TI2V-5B | `wan5b_vace_control.py` (VACE-style copied blocks, zero connectors), `wan5b_long_demo_control.py`, `wan5b_long_demo_microbatch.py`, `wan5b_six_to_four.py`, `wan5b_masked_completion.py`, `wan5b_sketch_objective.py` (flow-matching batch), `wan5b_native_weights.py` (loads the official weights), `configs/wan5b_copied10_relation_rgb_control.json`, `configs/wan5b_diffusers_transformer.json` |
| Contact up-weighting | `wan5b_contact_regions.py`, `wan5b_region_loss.py` |
| Joint video/action model | `icl_joint_c10_model.py`, `icl_joint_observations.py`, `icl_joint_action_data.py` |
| Demonstration swapping | `train_icl_joint_c10.py` (`--arm cf` pairs a robot episode with another recording of the same target) |
| Action head | `experiments/frozen_wm_action/action_head.py`, `native_targets.py`, `training_data.py` |
| Data readers and checks | `qc_token_lora_data.py`, `qc_token_rh20t_data.py`, `h2r_sim_mixed_data.py`, `qc_input_pipeline.py`, `qc_ready_training_pool.py`, `round_training_readiness.py`, `round20261105_holdouts.py`, `rh20t_cfg5_safe_npy.py`, `icl_joint_validation.py` |
| Training utilities | `qc_async_checkpoint.py`, `qc_fast_checkpoint.py`, `qc_resume_ledger.py`, `qc_rank_workload.py`, `copied_c_checkpoint_codec.py`, `icl_token_checkpoint.py` |
| Offline progress aligner (frozen teacher for human-robot frame correspondences) | [`aligner/`](aligner/): package, trained weights (`aligner/weights/`), training code, tests, and `aligner/tools/make_iwam_teacher.py`, which builds the `teacher.json` that Stage A reads |

The offline progress aligner that provides frame correspondences between paired human and robot videos is in [`aligner/`](aligner/) (see its [README](aligner/README.md#use-with-i-wam)). The RH20T region/alignment modules in `scripts/` (`relation_progress_alignment_pilot.py`, `rh20t_alignment_adaptation.py`, `train_relation_alignment_h2r_full.py`, `rh20t_cache_fast.py`, `round_actor_propagation.py`) are only imported by the frozen-teacher input cache of Stage A (`qc_full_data_cache.py`); use `aligner/` to train or run the aligner itself. Training the aligner needs the HOST SmoothDTW file (config key `host_smooth_dtw`), which is included at `aligner/offline_progress_aligner/vendor/host_smooth_dtw.py`.

## Training stages

| Stage | Entry point | What it trains | Config | GPUs |
|---|---|---|---|---|
| A | `scripts/train_qc_token_lora.py` | Copied control branch C (ten Wan blocks) and LoRA adapters on the frozen Wan2.2-TI2V-5B, conditioned on frozen relation tokens and the local demonstration RGB. The demonstration RGB starts mostly from the robot video and switches to human-only video while the hand mask grows; contact regions are up-weighted in the video loss. Starts from the official Wan weights. | `configs/round20261105/stage_A_qc_token_lora.json` | 8 (or 4 with gradient accumulation) |
| B | `scripts/pretrain_icl_dedicated_tokens.py` | The extractor Q's dedicated interaction tokens and their readout heads (region, local feature, gripper state, relative position, relative change, demonstration progress). The Stage A world model is read-only. | `configs/round20261105/stage_B_dedicated_pretrain.json` | 2 |
| C | `scripts/launch_round_stage_c.py` → `scripts/train_icl_joint_c10.py` | Joint training of C, LoRA, the dedicated tokens and the action-flow decoder with the video loss plus the token losses, demonstration swapping and simulated pairs mixed into each batch. `stage_C_C1.json` is the ablation without readout supervision. | `configs/round20261106/stage_C_00.json`, `stage_C_C1.json` | 8 |
| D | `scripts/cache_round_action_features.py`, `scripts/verify_round_action_features.py`, `experiments/frozen_wm_action/train_head.py` | Caches the frozen Stage C world-model features, then trains only the action head on them. | command-line arguments | 1 per shard / 1 |

`configs/round20261106/training_plan.json` lists the stage dependencies. `configs/round20261105/stage_C_joint.json` is the same Stage C recipe with the longer original update budget.

### Commands

Run everything from the runtime root (or set `IWAM_ROOT`) so that the relative paths in the configs resolve.

```bash
export IWAM_ROOT=/path/to/runtime_root        # contains data/, cache/, models/, runs/, third_party/
export IWAM_FLOW_MATCH=$IWAM_ROOT/third_party/diffsynth_flow_match.py
cd "$IWAM_ROOT"

# Stage A (8 GPUs)
python -m torch.distributed.run --standalone --nproc-per-node 8 \
    /path/to/this/repo/scripts/train_qc_token_lora.py \
    --config /path/to/this/repo/configs/round20261105/stage_A_qc_token_lora.json

# Stage B (2 GPUs)
python -m torch.distributed.run --standalone --nproc-per-node 2 \
    /path/to/this/repo/scripts/pretrain_icl_dedicated_tokens.py \
    --config /path/to/this/repo/configs/round20261105/stage_B_dedicated_pretrain.json

# Stage C (8 GPUs); prints the full torchrun command with --dry-run
python /path/to/this/repo/scripts/launch_round_stage_c.py \
    --config /path/to/this/repo/configs/round20261106/stage_C_00.json --runtime-root "$IWAM_ROOT"

# Stage D: cache frozen features (one process per GPU shard), verify them, train the head
python /path/to/this/repo/scripts/cache_round_action_features.py --root "$IWAM_ROOT" \
    --checkpoint checkpoints/round20261105/00/cf_step<STEP>.pt --output cache/action_features_00 --rank 0 --world 1
python /path/to/this/repo/scripts/verify_round_action_features.py --root "$IWAM_ROOT" --features cache/action_features_00
python /path/to/this/repo/experiments/frozen_wm_action/train_head.py --variant H0 --seed 0 \
    --data-root cache/action_features_00 --output-root runs/stage_D
```

With `round20261105_full_cohort` enabled (as in the shipped configs), each stage first runs a CPU readiness gate that checks every manifest entry and its hashes before any GPU work. The Stage C trainer also refuses to start on a GPU that is already in use unless `IWAM_ASSUME_EXCLUSIVE_GPUS=1` is set. The configs pin the recipe (world size, batch, update budget, seed); the trainers raise an error if these differ.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
# install a CUDA build of PyTorch that matches your driver first, then:
pip install -r requirements.txt
```

**Linux only.** Several trainers use `fcntl` file locks and `nvidia-smi`; the code does not run on Windows or macOS.

## Required external assets

| Asset | Where the code expects it | Override |
|---|---|---|
| Wan2.2-TI2V-5B weights (transformer shards, `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, `google/umt5-xxl` tokenizer) | `models/Wan2.2-TI2V-5B` (config key `base_model`) | `WAN22_CKPT_DIR` |
| Official Wan2.2 source code (`wan` package, for the native VAE and T5 encoder) | `third_party/Wan2.2` | `WAN22_CODE_DIR` |
| DiffSynth-Studio flow-matching scheduler (`diffsynth/schedulers/flow_match.py`, class `FlowMatchScheduler`) copied to a single file | `third_party/diffsynth_flow_match.py` | `IWAM_FLOW_MATCH` |
| RelateAnything source (`relsgg` package) and its checkpoint, for the frozen 512-D relation features | `tools/progress_relation512/vendor/RelateAnything`, `models/q_backbone_source/model.pth` (config `configs/round20261105/progress_relation512_h2r.json`) | `IWAM_RELATE_ANYTHING_DIR` |
| SAM2 (official repository and `sam2.1_hiera_large.pt`), only for recovering missing actor masks | `vendor/sam2_official`, `models/VACE-Annotators/sam2/` | - |

### Data format

The trainers read a runtime root with this layout (paths are set in the configs):

- `data/progress_q_h2r/manifest.json`: paired human/robot episodes (episode id, split, task, RGB paths and SHA-256, durations).
- `data/progress_relation512_regions/`, `cache/progress_relation512_h2r/`: automatic region tracks and cached RelateAnything relation features.
- `cache/qc_token_robot_latents_v1/`, `cache/qc_token_text.pt`: cached robot VAE latents and the text embedding of the fixed prompt (created by Stage A if missing).
- `data/qc_full_data_20260930/rh20t_manifest.json`, `output/frozen_alignment/teacher.json`: RH20T pairs and the frozen aligner teacher (`teacher.json` is built by `aligner/tools/make_iwam_teacher.py`).
- `data/round20261105/stage_C_sim_manifest.json` (+ validation manifest): simulated paired episodes for Stage C.
- `data/demo_swap_census.json`: target labels used for demonstration swapping.
- `receipts/streaming_preprocess/`: per-episode preprocessing receipts checked by the readiness gates.

The preprocessing scripts that build these files are not part of this release yet.

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `IWAM_ROOT` | Runtime root against which relative config paths resolve | repository root (Stage B/C), config `project_root` (Stage A) |
| `WAN22_CKPT_DIR` | Wan2.2-TI2V-5B checkpoint directory | config `base_model` |
| `WAN22_CODE_DIR` | Official Wan2.2 source tree | `<project_root>/third_party/Wan2.2` |
| `IWAM_FLOW_MATCH` | DiffSynth flow-matching scheduler file | `<root>/third_party/diffsynth_flow_match.py` |
| `IWAM_RELATE_ANYTHING_DIR` | RelateAnything source tree | config `upstream_source` |
| `IWAM_STAGE_A_CHECKPOINT` | Default Stage A checkpoint for `train_icl_joint_c10.py --checkpoint` | `<root>/runs/round20261105/00/stage_A/qc_step009274.pt` |
| `IWAM_CKPT_DIR` | Default Stage C checkpoint directory (`--ckpt-dir`) | `<root>/checkpoints/stage_C` |
| `IWAM_CENSUS` | Demonstration-swap census file | `<root>/data/demo_swap_census.json` |
| `IWAM_CHECKPOINT_PATH_PREFIX` | Absolute path prefix stored in older checkpoint configs, rewritten to `IWAM_ROOT` | empty (no rewriting) |
| `IWAM_ASSUME_EXCLUSIVE_GPUS` | Skip the idle-GPU check in Stage C | unset |
| `IWAM_CHECKPOINT_LOCK` | Optional lock file that serialises Stage C checkpoint writes | unset |
| `IWAM_INPUT_PIPELINE` | `baseline` disables the cached fast input path | unset |
| `IWAM_VAE_ENCODE_BATCH` | VAE encode batch size in Stage A (1-3) | 1 |
| `IWAM_CODE_SNAPSHOT` | Name recorded for the code snapshot in Stage A checkpoints | `<run>/code_snapshot.tar.gz` |

## Not included yet

- Evaluation scripts (RoboTwin 2.0, the simulated demonstration-following benchmark, real-robot evaluation).
- Model checkpoints.
- Training data, the data-preparation and annotation pipeline, and the simulated-pair generation.

These will be released later.

## Citation

```bibtex
@article{li2026iwam,
  title   = {I-WAM: Data-Efficient In-Context Learning from Human Videos
             with Supervised Interaction Tokens},
  author  = {Li, Wenzhen and Huang, Haojian and Zhang, Chenxu and Wu, Xiaofang
             and Zhang, Pingrui and Liu, Yanrui and Zhang, Li and Yin, Dongfu},
  journal = {arXiv preprint arXiv:2612.21000},
  year    = {2026}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE), with these exceptions:

- `aligner/` keeps the MIT License it was first released under ([aligner/LICENSE](aligner/LICENSE)).
- The aligner weights in `aligner/weights/` are under CC BY-NC 4.0 ([aligner/weights/LICENSE.md](aligner/weights/LICENSE.md)),
  because they were trained on RH20T data whose publisher does not allow commercial use of models trained on it.
- `scripts/host_demo_window.py` adapts code from HOST, and `aligner/offline_progress_aligner/vendor/host_smooth_dtw.py`
  is HOST's SmoothDTW file; both are under the MIT License ([licenses/HOST-MIT.txt](licenses/HOST-MIT.txt)).

Third-party models, code and data used at runtime keep their own licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
