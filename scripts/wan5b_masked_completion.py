"""Stage-one VACE spatial completion. Pixel masking precedes frozen VAE encoding."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def region_edit_mask(effector, objects, valid, size, dilation_fraction=.01):
    """A clip-wide motion tube hides vacated positions as well as current ones."""
    effector, objects = np.asarray(effector, bool), np.asarray(objects, bool)
    valid = np.asarray(valid, bool)
    if effector.ndim != 3 or objects.shape != effector.shape:
        raise ValueError('Expected aligned [frames,height,width] segmentations')
    if valid.shape != (len(effector),) or not valid.all():
        raise ValueError('Missing/invalid segmentation: exclude sample, do not invent background')
    if len(effector) < 2 or not effector.any() or not objects.any():
        raise ValueError('Both effector and object must be present')
    h, w = size
    tube = np.any(effector | objects, axis=0).astype(np.uint8)
    tube = cv2.resize(tube, (w, h), interpolation=cv2.INTER_NEAREST)
    radius = max(1, round(np.hypot(h, w)*dilation_fraction))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    tube = cv2.dilate(tube, kernel)
    if not 0 < tube.mean() < .85:
        raise ValueError('Degenerate region mask; inspect segmentation before training')
    result = np.repeat(tube[None], len(effector), axis=0)
    result[0] = 0  # Native Wan2.2 first-image condition remains fully observed.
    return result


def split_conditions(rgb, sketch, mask):
    """Output normalized pixels; zero here is neutral gray, not RGB black."""
    rgb, sketch, mask = np.asarray(rgb), np.asarray(sketch), np.asarray(mask)
    if rgb.dtype != np.uint8 or sketch.dtype != np.uint8:
        raise ValueError('RGB and sketch must be uint8')
    if rgb.shape != sketch.shape or rgb.shape[:-1] != mask.shape or rgb.shape[-1] != 3:
        raise ValueError('Condition images and mask must align within the SAME camera view')
    if not np.isin(mask, [0, 1]).all() or mask[0].any():
        raise ValueError('Binary edit mask with fully known first frame required')
    m = mask[..., None].astype(np.float32)
    known = (rgb.astype(np.float32)/127.5-1)*(1-m)
    reactive = (sketch.astype(np.float32)/127.5-1)*m
    return known, reactive


def pack_mask(mask, latent_frames, spatial_scale=16):
    """Official spatial-to-channel packing, adapted to native 5B first-frame ABI."""
    m = torch.as_tensor(mask, dtype=torch.float32)
    if m.ndim != 3:
        raise ValueError('Expected [frames,height,width]')
    frames, h, w = m.shape
    if h % spatial_scale or w % spatial_scale or frames % 4 != 1:
        raise ValueError('Mask must match VAE strides')
    if latent_frames != (frames-1)//4+1:
        raise ValueError('Unexpected temporal VAE compression')
    if not torch.all((m == 0) | (m == 1)) or m[0].any():
        raise ValueError('Binary edit mask with known first image required')
    s = spatial_scale
    packed = m.reshape(frames, h//s, s, w//s, s).permute(2,4,0,1,3)
    packed = packed.reshape(1,s*s,frames,h//s,w//s)
    packed = F.interpolate(packed, size=(latent_frames,h//s,w//s), mode='nearest-exact')
    packed[:,:,0] = 0
    return packed


@torch.no_grad()
def encode_sample(encoder, rgb, sketch, mask):
    """Use encoder.encode_pixels on GPU; never mask an already encoded true video."""
    known, reactive = split_conditions(rgb, sketch, mask)
    def encode_normalized(pixels):
        t = torch.from_numpy(np.ascontiguousarray(pixels)).permute(3,0,1,2)[None]
        return encoder.encode_pixels(t)
    target = encoder.encode(rgb)
    anchor = encoder.encode(rgb[:1])
    a, b = encode_normalized(known), encode_normalized(reactive)
    if target.shape != a.shape or a.shape != b.shape:
        raise ValueError('Encoded video grids disagree')
    a[:,:,0:1] = anchor
    b[:,:,0:1] = 0
    m = pack_mask(mask, target.shape[2]).to(a)
    return {'target':target, 'anchor':anchor, 'control':torch.cat((a,b,m),dim=1)}


def objective(model, schedule, target, anchor, text, control, noise=None, timestep=None):
    """Standard future flow matching; the completion task is defined by INPUT masks."""
    from wan5b_sketch_objective import flow_batch, flow_error, predict
    if control.shape[2:] != target.shape[2:]:
        raise ValueError('Control and target grids disagree')
    x, velocity, t, _ = flow_batch(schedule, target, anchor, noise, timestep)
    error = flow_error(predict(model,x,t,text,control), velocity)
    loss = (schedule.training_weight(t).to(error)*error).mean()
    return loss, {'correct_error':float(error.detach()), 'task':'spatial_completion',
                  'uses_observed_future_background':True}
