"""Identical segmentation-to-contact-candidate rules for human and robot views."""
import cv2
import numpy as np


def contact_regions(effector, objects, radius_fraction=.01, segmentation_reliability=1.0):
    effector = np.asarray(effector, dtype=bool)
    objects = np.asarray(objects, dtype=bool)
    if effector.ndim != 2 or objects.shape != effector.shape:
        raise ValueError('Expected two matching image masks')
    if not 0 <= segmentation_reliability <= 1:
        raise ValueError('Reliability must be in [0,1]')
    h, w = effector.shape
    # Missing / implausible masks are UNKNOWN, never evidence of no contact.
    valid = (8 <= effector.sum() <= .55*h*w and
             8 <= objects.sum() <= .65*h*w)
    empty = np.zeros((h,w),np.uint8)
    if not valid:
        return {'valid':False,'effector':effector.astype(np.uint8),
                'object':objects.astype(np.uint8),'contact':empty,'activity':0.,'confidence':empty.astype(np.float32),'score':0.}
    radius = max(1, round(np.hypot(h,w)*radius_fraction))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    # Include BOTH the effector side and object side of each interface.
    near_object = cv2.dilate(objects.astype(np.uint8),kernel).astype(bool)
    near_effector = cv2.dilate(effector.astype(np.uint8),kernel).astype(bool)
    contact = ((effector & near_object) | (objects & near_effector)).astype(np.uint8)
    distance = cv2.distanceTransform((~objects).astype(np.uint8),cv2.DIST_L2,5)
    gap = max(0.,float(distance[effector].min())-1.)
    score = float(segmentation_reliability*np.exp(-2*(gap/radius)**2)) if contact.any() else 0.
    return {'valid':True,'effector':effector.astype(np.uint8),
            'object':objects.astype(np.uint8),'contact':contact,
            'activity':float(contact.sum() >= 4),'score':score,
            'confidence':contact.astype(np.float32)*score}


def paired_activity(human_activity, robot_activity, human_valid, robot_valid):
    """Swap-invariant temporal emphasis, with equal human/robot coefficients."""
    valid=np.asarray(human_valid,bool)&np.asarray(robot_valid,bool)
    value=.5*(np.asarray(human_activity,np.float32)+np.asarray(robot_activity,np.float32))
    return np.where(valid,value,0).astype(np.float32),valid


def temporal_confidence(scores, valid):
    """Symmetric three-frame support, never increasing an isolated score."""
    scores=np.asarray(scores,np.float32);valid=np.asarray(valid,bool)
    clean=np.where(valid,scores,0)
    padded=np.pad(clean,(1,1),mode='edge')
    support=(padded[:-2]+padded[1:-1]+padded[2:])/3
    return np.minimum(clean,support)


def confidence_weights(confidence, maximum=4.):
    confidence=np.asarray(confidence,np.float32)
    if maximum<1 or not np.isfinite(confidence).all() or (confidence<0).any() or (confidence>1).any():
        raise ValueError('Invalid contact confidence')
    return 1+(maximum-1)*confidence
