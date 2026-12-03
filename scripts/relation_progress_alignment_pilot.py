"""Offline temporal alignment pilot on verified frozen relation features.

Uses the attributed HOST SmoothDTW implementation. Frame indices supervise only
within-sequence cycle return, never cross-human/robot correspondence. This is a
small adaptation experiment, not a reproduction of HOST or a deployed locator.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def load_dtw(path):
    spec = importlib.util.spec_from_file_location("host_smooth_dtw", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.smooth_dtw_probs


def prepare_data(cfg):
    root = Path(cfg["relation_cache"])
    records = json.loads(Path(cfg["manifest"]).read_text())["records"]
    selected, skipped, packets = [], [], {}
    for split, limit in (("train", cfg["train_per_task"]),
                         ("validation", cfg["validation_per_task"])):
        for task in cfg["tasks"]:
            candidates = [r for r in records if r["split"] == split and r["task"] == task
                          and r["episode_id"].startswith("v0__")]
            candidates.sort(key=lambda r: hashlib.sha256(
                f'{cfg["seed"]}:{r["episode_id"]}'.encode()).hexdigest())
            accepted = 0
            for row in candidates:
                path = root / row["cache_name"]
                receipt = path.with_suffix(".json")
                if not path.is_file() or not receipt.is_file():
                    continue
                meta = json.loads(receipt.read_text())
                if sha(path) != meta["sha256"]:
                    raise ValueError(f"Cache SHA mismatch: {row['episode_id']}")
                p = torch.load(path, map_location="cpu", weights_only=False)
                assert p["schema"] == "progress_relation512_v1" and p["feature_width"] == 512
                assert p["source_sha256"] == row["source_sha256"]
                assert p["split"] == row["split"] and p["episode_id"] == row["episode_id"]
                if len(p["source_indices"]) < cfg["sample_frames"]:
                    skipped.append({"episode": row["episode_id"], "reason": "too_few_relation_frames"})
                    continue
                packed = {"row": row, "indices": p["source_indices"].numpy(),
                          "frame_count": int(p["source_frame_count"])}
                for side in ("human", "robot"):
                    s = p[side]
                    assert s["features"].shape[1] == 512 and torch.isfinite(s["features"]).all()
                    frames = [s["features"][a:b].float() for a, b in zip(s["offsets"][:-1], s["offsets"][1:])]
                    assert all(len(f) > 0 for f in frames)
                    packed[side] = frames
                selected.append({**row, "cache_sha256": meta["sha256"],
                                 "relation_checkpoint_sha256": p["relation_checkpoint_sha256"],
                                 "relation_frames": len(p["source_indices"])})
                packets[row["episode_id"]] = packed
                accepted += 1
                if accepted == limit:
                    break
            if accepted != limit:
                raise ValueError(f"Not enough verified {split}/{task} caches: {accepted}/{limit}")
    train_hashes = {r["source_sha256"] for r in selected if r["split"] == "train"}
    val_hashes = {r["source_sha256"] for r in selected if r["split"] == "validation"}
    assert not train_hashes & val_hashes
    return selected, packets, skipped


class RelationTemporalAdapter(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.pair = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim), nn.GELU())
        self.score = nn.Linear(dim, 1)
        self.temporal = nn.Conv1d(dim, dim, 3)
        self.readout = nn.Sequential(nn.LayerNorm(dim * 3), nn.Linear(dim * 3, dim),
                                     nn.GELU(), nn.Linear(dim, dim))

    def forward(self, pairs, valid):
        # No object IDs, source frame index or normalized timestamp enters here.
        x = self.pair(pairs)
        scores = self.score(x).squeeze(-1).masked_fill(~valid, -1e4)
        pooled = (scores.softmax(-1).unsqueeze(-1) * x).sum(-2)
        previous = torch.cat((pooled[:, :1], pooled[:, :-1]), dim=1)
        motion = pooled - previous
        history = self.temporal(F.pad(pooled.transpose(1, 2), (2, 0), mode="replicate")).transpose(1, 2)
        return F.normalize(self.readout(torch.cat((pooled, motion, history), dim=-1)), dim=-1)


def sample_indices(length, count, rng=None, power=None):
    positions = np.linspace(0, 1, count)
    if rng is not None:
        power = float(rng.uniform(0.65, 1.65))
    if power is not None:
        positions = positions ** power
    if rng is not None:
        positions[1:-1] += rng.uniform(-0.25 / count, 0.25 / count, count - 2)
        positions = np.clip(np.sort(positions), 0, 1)
    return np.rint(positions * (length - 1)).astype(int)


def pack_batch(items, side, index_lists, device):
    kmax = max(len(p[side][int(i)]) for p, inds in zip(items, index_lists) for i in inds)
    batch = torch.zeros(len(items), len(index_lists[0]), kmax, 512)
    mask = torch.zeros(batch.shape[:-1], dtype=torch.bool)
    source_positions = []
    for b, (p, indices) in enumerate(zip(items, index_lists)):
        for t, i in enumerate(indices):
            values = p[side][int(i)]
            batch[b, t, :len(values)] = values
            mask[b, t, :len(values)] = True
        source_positions.append(p["indices"][indices] / max(1, p["frame_count"] - 1))
    return batch.to(device), mask.to(device), torch.tensor(np.asarray(source_positions), device=device, dtype=torch.float32)


def cycle_direction(a, b, source_positions, cfg, dtw):
    sim = -torch.cdist(a, b).square() / cfg["similarity_temperature"]
    beta, path = dtw(sim, gamma_s=cfg["dtw_gamma"], gamma_f=cfg["dtw_column_temperature"],
                     bidirectional=True, method="anti_diag", return_cost=True)
    soft_matches = beta @ b
    cycle = (-torch.cdist(soft_matches, a).square() / cfg["similarity_temperature"]).softmax(-1)
    positions = source_positions[:, None, :]
    mean = (cycle * positions).sum(-1)
    variance = (cycle * (positions - mean[..., None]).square()).sum(-1).clamp_min(1e-4)
    loss = ((mean - source_positions).square() / variance
            + cfg["cycle_variance_weight"] * variance.log()).mean()
    return loss, (path / (a.shape[1] + b.shape[1])).mean(), (mean - source_positions).abs().mean()


def objective(a, b, pa, pb, cfg, dtw):
    la, ca, ea = cycle_direction(a, b, pa, cfg, dtw)
    lb, cb, eb = cycle_direction(b, a, pb, cfg, dtw)
    cycle, path = (la + lb) / 2, (ca + cb) / 2
    total = cycle + cfg["path_loss_weight"] * path
    return total, {"loss": float(total.detach()), "cycle_loss": float(cycle.detach()),
                   "path_loss": float(path.detach()), "cycle_return_mae": float(((ea + eb) / 2).detach())}


def hard_dtw(cost):
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    accumulated = np.full((n + 1, m + 1), np.inf)
    accumulated[0, 0] = 0
    moves = np.zeros((n, m), dtype=np.uint8)
    for i in range(n):
        for j in range(m):
            previous = [accumulated[i, j], accumulated[i, j + 1], accumulated[i + 1, j]]
            k = int(np.argmin(previous))
            moves[i, j] = k
            accumulated[i + 1, j + 1] = cost[i, j] + previous[k]
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i or j:
        k = moves[i, j]
        if k == 0:
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
        path.append((i, j))
    path.reverse()
    mapping = np.array([np.mean([j for x, j in path if x == i]) for i in range(n)])
    assert (np.diff(mapping) >= -1e-6).all()
    return mapping, path, float(np.mean([cost[i, j] for i, j in path]))


@torch.inference_mode()
def embed(model, item, side, indices, device):
    pairs, valid, _ = pack_batch([item], side, [indices], device)
    if model is None:
        normalized = F.normalize(pairs, dim=-1)
        result = (normalized * valid[..., None]).sum(-2) / valid.sum(-1, keepdim=True)
        return F.normalize(result, dim=-1)[0].cpu().numpy()
    return model(pairs, valid)[0].cpu().numpy()


def alignment(a, b):
    similarity = np.clip(a @ b.T, -1, 1)
    mapping, path, cost = hard_dtw(1 - similarity)
    return mapping, similarity, path, cost


@torch.inference_mode()
def evaluate(model, items, cfg, dtw, device):
    model.eval()
    metrics = []
    for item in items:
        ind = sample_indices(len(item["indices"]), cfg["sample_frames"])
        x, mx, px = pack_batch([item], "human", [ind], device)
        y, my, py = pack_batch([item], "robot", [ind], device)
        _, met = objective(model(x, mx), model(y, my), px, py, cfg, dtw)
        metrics.append(met)
    return {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}


def self_test(cfg, dtw, device):
    # Check real gradients, permutation invariance and causal prefix semantics.
    torch.manual_seed(1234)
    net = RelationTemporalAdapter(cfg["hidden_dim"]).to(device).eval()
    x = torch.randn(2, 12, 5, 512, device=device)
    valid = torch.ones(2, 12, 5, dtype=torch.bool, device=device)
    y = x[:, :, torch.tensor([2, 0, 4, 1, 3], device=device)]
    assert torch.allclose(net(x, valid), net(y, valid), atol=2e-6)
    changed = x.clone(); changed[:, 8:] = torch.randn_like(changed[:, 8:])
    assert torch.allclose(net(x, valid)[:, :8], net(changed, valid)[:, :8], atol=2e-6)
    a, b = net(x, valid), net(x.flip(2) + 0.05 * torch.randn_like(x), valid)
    p = torch.linspace(0, 1, 12, device=device)[None].expand(2, -1)
    loss, _ = objective(a, b, p, p, cfg, dtw); loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    features = F.normalize(torch.randn(48, 64), dim=-1).numpy()
    indices = np.rint(np.linspace(0, 1, 48) ** 1.6 * 47).astype(int)
    mapped, _, _, _ = alignment(features[indices], features)
    assert np.mean(np.abs(mapped - indices)) < 1.0
    return {"permutation_invariance": True, "causal_prefix": True, "finite_backward": True,
            "synthetic_dtw_warp": True, "source_timestamps_input": False}


def export_results(model, initial_model, items, cfg, history, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(cfg["output"])
    gallery = out / "gallery"; gallery.mkdir(exist_ok=True)
    details = []
    for item in items:
        row = item["row"]; name = row["episode_id"]
        folder = gallery / name; folder.mkdir(exist_ok=True)
        indices = sample_indices(len(item["indices"]), cfg["evaluation_frames"])
        source = item["indices"][indices]
        progress = source / max(1, item["frame_count"] - 1)
        entries = {}
        for label, current in (("frozen_relation", None), ("initialized_adapter", initial_model), ("trained_adapter", model)):
            human = embed(current, item, "human", indices, device)
            robot = embed(current, item, "robot", indices, device)
            mapping, similarity, path, path_cost = alignment(robot, human)
            matched_progress = np.interp(mapping, np.arange(len(indices)), progress)
            nearest = similarity.argmax(-1)
            rng = np.random.default_rng(cfg["seed"] + 9)
            _, _, _, shuffled_cost = alignment(robot, human[rng.permutation(len(human))])
            warp_ind = sample_indices(len(item["indices"]), len(indices), power=1.6)
            warped = embed(current, item, "robot", warp_ind, device)
            warp_mapping, _, _, _ = alignment(warped, robot)
            matched_source = np.interp(warp_mapping, np.arange(len(indices)), source)
            # Known same-video resampling only; NOT a human/robot accuracy metric.
            warp_mae = np.mean(np.abs(matched_source - item["indices"][warp_ind])) / max(1, item["frame_count"] - 1)
            clock_mae = np.mean(np.abs(source - item["indices"][warp_ind])) / max(1, item["frame_count"] - 1)
            entries[label] = {"matched_human_source_frames": np.interp(mapping, np.arange(len(indices)), source).tolist(),
                              "matched_human_progress": matched_progress.tolist(),
                              "frame_index_reference_deviation_not_semantic_accuracy": float(np.mean(np.abs(matched_progress - progress))),
                              "path_cost": path_cost, "shuffled_path_cost": shuffled_cost,
                              "same_video_warp_mae": float(warp_mae), "same_video_clock_mae": float(clock_mae)}
            if label == "trained_adapter":
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
                axes[0].imshow(similarity, origin="lower", aspect="auto", cmap="viridis", extent=[0, 1, 0, 1])
                path_array = np.asarray(path)
                axes[0].plot(path_array[:, 1] / (len(indices)-1), path_array[:, 0] / (len(indices)-1), color="white", lw=1.5)
                axes[0].set(xlabel="Human sampled sequence", ylabel="Robot sampled sequence", title="Visual similarity + monotone path")
                axes[1].plot(progress, progress, "--", color="#888888", label="Equal source-frame reference (not GT)")
                axes[1].plot(progress, entries["frozen_relation"]["matched_human_progress"], color="#e5a241", label="Frozen relation + DTW")
                axes[1].plot(progress, matched_progress, color="#147d92", label="Trained adapter + DTW")
                axes[1].set(xlabel="Robot source-frame fraction", ylabel="Matched human source-frame fraction", ylim=(-.02,1.02))
                axes[1].legend(fontsize=8)
                fig.savefig(folder / "alignment.png", dpi=150); plt.close(fig)
                np.savez_compressed(folder / "alignment_arrays.npz", similarity=similarity, robot_source_frames=source,
                                    human_source_frames=source, mapping=mapping)
        report = {"episode_id": name, "task": row["task"], "split": row["split"], "source": row["path"],
                  "robot_source_frames": source.tolist(), "source_frame_count": item["frame_count"],
                  "automatic_label_status": "candidate_only_not_approved_for_training",
                  "results": entries}
        save_json(folder / "alignment.json", report)
        details.append(report)
    aggregate = {}
    for key in ("frozen_relation", "initialized_adapter", "trained_adapter"):
        aggregate[key] = {k: float(np.mean([d["results"][key][k] for d in details]))
                          for k in details[0]["results"][key] if isinstance(details[0]["results"][key][k], float)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for phase, color in (("train", "#147d92"), ("validation", "#e5a241")):
        values = [r for r in history if r["phase"] == phase]
        axes[0].plot([r["step"] for r in values], [r["loss"] for r in values], color=color, label=phase, alpha=.8)
        axes[1].plot([r["step"] for r in values], [r["cycle_return_mae"] for r in values], color=color, label=phase, alpha=.8)
    axes[0].set(title="Self-supervised objective", xlabel="Optimizer step")
    axes[1].set(title="Within-sequence cycle return error", xlabel="Optimizer step")
    for ax in axes: ax.legend()
    fig.savefig(gallery / "training.png", dpi=150); plt.close(fig)
    save_json(out / "results.json", {"scope": "32 training pairs / 8 held-out validation pairs; diagnostic only",
              "metrics_are_not_cross_embodiment_semantic_accuracy": True, "aggregate": aggregate, "episodes": details})
    return aggregate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output"]); out.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out / "run.lock").open("a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "complete.json").exists() and not args.self_test_only:
        raise RuntimeError("This finite pilot already completed; preserve its outputs")
    torch.set_num_threads(cfg["cpu_threads"])
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_limit_fraction"], device)
    dtw = load_dtw(cfg["host_smooth_dtw"])
    checks = self_test(cfg, dtw, device)
    save_json(out / "self_test.json", checks)
    if args.self_test_only:
        print(json.dumps(checks), flush=True); return
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    started = time.time()
    state = {"phase": "loading_verified_relation_cache", "pid": os.getpid(), "started_unix": started,
             "config": cfg, "step": 0, "vae_jobs_modified": False}
    save_json(out / "status.json", state)
    rows, packets, skipped = prepare_data(cfg)
    save_json(out / "manifest.json", {"records": rows, "skipped": skipped,
              "source_manifest_sha256": sha(cfg["manifest"]), "test_split_used": False})
    train = [packets[r["episode_id"]] for r in rows if r["split"] == "train"]
    val = [packets[r["episode_id"]] for r in rows if r["split"] == "validation"]
    model = RelationTemporalAdapter(cfg["hidden_dim"]).to(device)
    initial = RelationTemporalAdapter(cfg["hidden_dim"]).to(device)
    initial.load_state_dict(model.state_dict()); initial.eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    state.update(train_pairs=len(train), validation_pairs=len(val), parameters=sum(p.numel() for p in model.parameters()))
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(out / "tensorboard"))
    history = []
    rng = np.random.default_rng(cfg["seed"])

    def log(phase, step, metrics):
        value = {"phase": phase, "step": step, "wall_time": time.time(), **metrics}
        history.append(value)
        with (out / "metrics.jsonl").open("a") as f: f.write(json.dumps(value) + "\n")
        for k, v in metrics.items(): writer.add_scalar(f"{phase}/{k}", v, step)
        if phase == "validation" or step % 50 == 0: print(json.dumps(value), flush=True)

    log("validation", 0, evaluate(model, val, cfg, dtw, device))
    for step in range(1, cfg["steps"] + 1):
        model.train()
        samples = [train[int(i)] for i in rng.integers(0, len(train), cfg["batch_size"])]
        ia = [sample_indices(len(p["indices"]), cfg["sample_frames"], rng) for p in samples]
        ib = [sample_indices(len(p["indices"]), cfg["sample_frames"], rng) for p in samples]
        x, mx, px = pack_batch(samples, "human", ia, device)
        y, my, py = pack_batch(samples, "robot", ib, device)
        factor = min(1.0, step / cfg["warmup_steps"])
        if step > cfg["warmup_steps"]:
            fraction = (step-cfg["warmup_steps"]) / (cfg["steps"]-cfg["warmup_steps"])
            factor = cfg["min_lr_ratio"] + (1-cfg["min_lr_ratio"]) * (1+math.cos(math.pi*fraction))/2
        lr = cfg["learning_rate"] * factor
        for group in optimizer.param_groups: group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss, met = objective(model(x, mx), model(y, my), px, py, cfg, dtw)
        if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite loss at {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        if not torch.isfinite(norm): raise FloatingPointError(f"Non-finite gradient at {step}")
        optimizer.step()
        log("train", step, {**met, "learning_rate": lr, "grad_norm": float(norm)})
        state.update(phase="training_temporal_adapter", step=step, updated_unix=time.time(), **met)
        if step % 10 == 0: save_json(out / "status.json", state)
        if step % 100 == 0 or step == cfg["steps"]:
            log("validation", step, evaluate(model, val, cfg, dtw, device))
            checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                          "config": cfg, "numpy_rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(),
                          "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
            temp = out / "latest.pt.tmp"; torch.save(checkpoint, temp); temp.replace(out / "latest.pt")
            writer.flush()
    state.update(phase="exporting_diagnostic", updated_unix=time.time()); save_json(out / "status.json", state)
    model.eval()
    aggregate = export_results(model, initial, val, cfg, history, device)
    writer.close()
    state.update(phase="complete", finished_unix=time.time(), updated_unix=time.time(), aggregate=aggregate,
                 checkpoint_sha256=sha(out / "latest.pt"),
                 peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
    save_json(out / "status.json", state); save_json(out / "complete.json", state)
    print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
