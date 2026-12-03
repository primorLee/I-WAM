"""One source-frame target per human VAE time; keep complete RGB and raw labels."""
import torch

POLICY = 'one_visible_source_sample_per_human_vae_time_v1'


def representative_times(source_frames, region_valid):
    times = torch.as_tensor(source_frames, dtype=torch.long, device=region_valid.device)
    if times.ndim != 1 or region_valid.dtype != torch.bool or region_valid.ndim != 2 or region_valid.shape[1] != len(times):
        raise ValueError('Human source time / visibility dimensions differ')
    if not len(times) or times.min() < 0 or (times[1:] <= times[:-1]).any():
        raise ValueError('Human source frames must be strictly increasing')
    bins = (times + 3) // 4
    selected = torch.zeros_like(times, dtype=torch.bool)
    visible = region_valid.any(0)
    for index in torch.unique_consecutive(bins).tolist():
        candidates = torch.where(bins == index)[0]
        observed = candidates[visible[candidates]]
        # Visibility chooses a supervised observation, never its state/class label.
        selected[(observed if len(observed) else candidates)[-1]] = True
    previous = torch.full_like(times, -1)
    chosen = torch.where(selected)[0]
    previous[chosen[1:]] = chosen[:-1]
    return selected, previous


def validate_unique_readouts(indices, target):
    active = (target['mask_valid'].any(0) | target['feature_valid'].flatten(2).any(2).any(0)
              | target['center_valid'].any(0) | target['paired_robot_gripper_valid'])
    if len(indices[active].unique()) != int(active.sum()):
        raise ValueError('One human VAE token receives multiple original-frame targets')

