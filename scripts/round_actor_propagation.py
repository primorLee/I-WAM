"""Frozen SAM2 recovery of observed actor masks; empty predictions remain unknown."""
from pathlib import Path
import tempfile
import sys

import numpy as np
import torch
from PIL import Image


def propagate_actor(engine, rgbs, groups, metadata):
    anchors=[]
    for i,(gs,meta) in enumerate(zip(groups,metadata)):
        recs=meta.get('detections',[])
        if len(gs)==len(recs):
            actors=[g[2] for g,r in zip(gs,recs) if r.get('effector') and g[2].any()]
            if actors:anchors.append((i,np.logical_or.reduce(actors)))
    receipt=dict(method='official_SAM2.1_large_bidirectional_actor_tracking',
                 attempted=True,seed_frames=[i for i,_ in anchors],recovered_frames=[])
    if not anchors:
        receipt['result']='no_verified_actor_seed; local input remains unknown'
        return groups,metadata,receipt
    root=Path(engine.cfg['project_root'])
    if not hasattr(engine,'actor_video_tracker'):
        sys.path.insert(0,str(root/'vendor/sam2_official'))
        from sam2.build_sam import build_sam2_video_predictor
        engine.actor_video_tracker=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml',
            str(root/'models/VACE-Annotators/sam2/sam2.1_hiera_large.pt'),device=engine.device,apply_postprocessing=False)
        engine.actor_video_tracker.eval().requires_grad_(False)
    predictor=engine.actor_video_tracker
    with tempfile.TemporaryDirectory(prefix='iwam-actor-tracking-',dir=root/'cache') as tmp:
        for i,rgb in enumerate(rgbs):Image.fromarray(rgb).save(Path(tmp)/f'{i:06d}.jpg',quality=100,subsampling=0)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            state=predictor.init_state(video_path=tmp,offload_video_to_cpu=True,offload_state_to_cpu=True)
            try:
                for i,mask in anchors:predictor.add_new_mask(state,frame_idx=i,obj_id=1,mask=mask)
                first=anchors[0][0];passes=[predictor.propagate_in_video(state,start_frame_idx=first)]
                if first:passes.append(predictor.propagate_in_video(state,start_frame_idx=first,reverse=True))
                for sequence in passes:
                    for i,ids,logits in sequence:
                        if any(j==i for j,_ in anchors):continue
                        mask=(logits[0,0]>0).cpu().numpy()
                        yy,xx=np.where(mask)
                        if len(xx)<8 or len(xx)>.8*mask.size:continue
                        # Failed per-frame detections supplied no usable groups.
                        # Keep a single real propagated actor, with no invented object.
                        if groups[i]:continue
                        box=np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])
                        groups[i]=[(1,box,mask)]
                        metadata[i]=dict(detections=[dict(name='propagated actor',effector=True,score=1.,
                            score_is_detector_probability=False,box=box.tolist())],actor_state='present',
                            region_annotation='SAM2_video_propagated_actor_only',previous_detection=metadata[i])
                        receipt['recovered_frames'].append(int(i))
            finally:state.clear()
    receipt['result']='empty_or_unresolved_masks_remain_unknown'
    return groups,metadata,receipt
