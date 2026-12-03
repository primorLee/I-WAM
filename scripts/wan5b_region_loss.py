"""Region weighting on robot-target flow coordinates, never human-image coordinates.

Masks must be aligned to the target latent grid by the label preparation pipeline.
This module does not infer contact, generate labels, or change VACE attention.
"""
import torch


def region_weights(robot_effector, robot_contact, human_time_importance=None,
                   effector_weight=2.0, contact_weight=4.0):
    """Return B,1,T,H,W weights. Human importance is temporal, not spatial.

    Human importance, when supplied, is B,1,T,1,1 in [0,1]. It strengthens
    the corresponding robot effector/contact regions rather than copying pixels.
    Contact masks may be candidate regions; their provenance belongs in metadata.
    """
    if robot_effector.shape != robot_contact.shape or robot_effector.ndim != 5:
        raise ValueError('Expected matching B,1,T,H,W robot masks')
    if robot_effector.shape[1] != 1:
        raise ValueError('Region masks must have one channel')
    if effector_weight < 1 or contact_weight < effector_weight:
        raise ValueError('Require contact_weight >= effector_weight >= 1')
    for mask in (robot_effector, robot_contact):
        if not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
            raise ValueError('Masks must be finite and in [0,1]')
    emphasis = torch.maximum((effector_weight-1)*robot_effector.float(),
                             (contact_weight-1)*robot_contact.float())
    if human_time_importance is not None:
        expected = (robot_effector.shape[0], 1, robot_effector.shape[2], 1, 1)
        if tuple(human_time_importance.shape) != expected:
            raise ValueError('Human importance must be temporal, not a human spatial mask')
        if (not torch.isfinite(human_time_importance).all()
                or (human_time_importance < 0).any() or (human_time_importance > 1).any()):
            raise ValueError('Human importance must be in [0,1]')
        emphasis = emphasis * (1 + human_time_importance.float())
    return (1 + emphasis).detach()


def weighted_flow_error(prediction, velocity, weights=None, known_frames=1):
    """Exclude the known latent prefix; normalize to preserve global loss scale."""
    if prediction.shape != velocity.shape or prediction.ndim != 5:
        raise ValueError('Expected matching B,C,T,H,W flow tensors')
    if not 1 <= known_frames < prediction.shape[2]:
        raise ValueError('At least one future latent is required')
    error = (prediction[:, :, known_frames:].float() - velocity[:, :, known_frames:].float()).square()
    if weights is None:
        return error.mean()
    expected = (prediction.shape[0], 1, *prediction.shape[2:])
    if tuple(weights.shape) != expected:
        raise ValueError('Weights must match robot target latent coordinates')
    if not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Weights must be finite and positive')
    w = weights[:, :, known_frames:].float().detach()
    # Normalize each sample independently; masks cannot change its batch weight.
    numerator = (error * w).sum(dim=(1, 2, 3, 4))
    denominator = w.sum(dim=(1, 2, 3, 4)) * error.shape[1]
    return (numerator / denominator).mean()


def contact_confidence_weights(robot_contact_region, human_confidence, robot_confidence, maximum=4.):
    """Equal temporal coefficients; robot mask only supplies target coordinates.

    Inputs are B,1,T,H,W robot interface and B,1,T,1,1 paired confidence.
    Scores are pseudo-label confidence, not calibrated contact probabilities.
    """
    shape=robot_contact_region.shape
    if len(shape)!=5 or shape[1]!=1 or maximum<1:
        raise ValueError('Invalid mask or maximum weight')
    expected=(shape[0],1,shape[2],1,1)
    if tuple(human_confidence.shape)!=expected or tuple(robot_confidence.shape)!=expected:
        raise ValueError('Paired confidence must align in time')
    for x in (robot_contact_region,human_confidence,robot_confidence):
        if not torch.isfinite(x).all() or (x<0).any() or (x>1).any():
            raise ValueError('Contact inputs must be in [0,1]')
    joint=.5*(human_confidence.float()+robot_confidence.float())
    return (1+(maximum-1)*robot_contact_region.float()*joint).detach()
