"""Prepare observed RGB features and separately held supervision for C10 joint training."""
from collections import OrderedDict
import hashlib,io,json,zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from wan5b_q_compact import mask_feature_targets
from wan5b_q_dedicated_targets import observed_geometry
from icl_joint_action_data import action_window

def resize_occupancy(mask,width=192,height=128):
    value=cv2.resize(mask.astype(np.float32),(width,height),interpolation=cv2.INTER_AREA)
    # OpenCV area interpolation can overshoot 1 by one float32 ULP.
    if not np.isfinite(value).all() or value.min() < -1e-6 or value.max()>1+1e-6:
        raise ValueError('Invalid mask occupancy after area interpolation')
    return np.clip(value,0,1)

class JointObservations:
    def __init__(self,root,cfg,demos,vae,device,extra_rows=()):
        self.root,self.cfg,self.demos,self.vae,self.device=Path(root),cfg,demos,vae,device
        self.rows={r['episode_id']:r for rows in demos.data.records.values() for r in rows}
        from train_icl_joint_c10 import remap
        for row in extra_rows:
            row=remap(row)
            if row['episode_id'] in self.rows:assert row['source_sha256']==self.rows[row['episode_id']]['source_sha256']
            self.rows[row['episode_id']]=row
        self.base=Path(cfg['h2r_annotation_overlay']);self.checked=set();self.humans=OrderedDict();self.labels={}

    def checked_path(self,path,expected):
        p=Path(path)
        if p not in self.checked:
            from copied_c_checkpoint_codec import digest_file
            actual=digest_file(p)
            if actual!=expected:raise ValueError('Supervision source hash differs: '+str(p))
            self.checked.add(p)
        return p

    def label(self,ep):
        if ep not in self.labels:
            p=self.base/'data/h2r_q_independent_labels_v4'/ep/'labels.json'
            d=json.loads(p.read_text());assert d['episode']==ep
            g=self.base/'data/h2r_gripper_state_v1/episodes'/(ep+'.json')
            g=self.checked_path(g,d['gripper_state_source']['sha256'])
            values=json.loads(g.read_text())
            assert values['frame_count']==self.rows[ep]['frames'] and values['convention']=={'0':'closed','1':'open'}
            assert values['episode']==ep and values['source']==self.rows[ep]['source']
            assert values['schema']=='h2r_gripper_state_v1' and values['source_field']=='/gripper_state'
            assert values['label_scope']=='robot_actual_observation' and values['physical_contact'] is False
            assert values['source_frame_indices']==list(range(self.rows[ep]['frames']))
            d['_gripper']=np.asarray([float('nan') if v is None else v for v in values['values']],np.float32)
            self.labels[ep]=d
        return self.labels[ep]

    @torch.no_grad()
    def human(self,ep):
        from round_local_rgb import read_source_rgb
        if ep not in self.humans:
            row=self.rows[ep];source=row.get('human_rgb')
            rgb_source=(dict(kind='video',path=source['path'],sha256=source['sha256']) if source
                else dict(kind='hdf5',path=row['path'],sha256=row['source_sha256'],camera='human_camera'))
            # Entire known demonstration, temporally sampled with retained native indices.
            # 65 input frames -> 17 causal VAE positions. Never sample robot future here.
            indices=np.rint(np.linspace(0,row['frames']-1,65)).astype(int)
            if len(set(indices[::4]))!=17:raise ValueError('Demo too short for unique observed-token readouts')
            pixels=read_source_rgb({'rgb':rgb_source},indices.tolist(),192,128)
            x=torch.from_numpy(pixels).permute(3,0,1,2).to(self.device).float()/127.5-1
            with torch.autocast(self.device.type,dtype=torch.bfloat16):
                z=torch.stack(self.vae.encode([x])).detach()
            assert z.shape==(1,48,17,8,12)
            self.humans[ep]=(z.cpu(),tuple(int(v) for v in indices[::4]))
            while len(self.humans)>128:self.humans.popitem(last=False)
        self.humans.move_to_end(ep)
        z,times=self.humans[ep]
        return z.to(self.device),times

    def targets(self,ep,side,indices,z):
        from progress_relation512_cache import region_arrays
        label=self.label(ep);groups=label['object_groups'][side]
        times=np.asarray(indices,np.int64)
        grip=label['_gripper'][times];valid=np.isfinite(grip)&np.isin(grip,[0.,1.])
        target={'gripper_state':torch.from_numpy(np.nan_to_num(grip)[:,None]).to(self.device),
                'gripper_valid':torch.from_numpy(valid[:,None]).to(self.device)}
        if len(groups)>6:
            target['geometry_omitted_reason']='more_than_six_objects_no_silent_track_discard';return target
        path=self.checked_path(self.base/'data/h2r_ram_dino_sam_q_batch_v1/episodes'/ep/side/'masks.zip',label['geometry_hashes'][side])
        masks=np.zeros((len(groups),len(times),128,192),np.float32);known=np.zeros((len(groups),len(times)),bool)
        lookup={g['id']:i for i,g in enumerate(groups)}
        with zipfile.ZipFile(path) as archive:
            names=set(archive.namelist())
            for t,index in enumerate(times):
                name=f'{index:06d}.npz'
                if name not in names:continue  # source has no mask: unknown, never a negative
                with np.load(io.BytesIO(archive.read(name)),allow_pickle=False) as packet:
                    regions=region_arrays(packet['masks'],packet['obj_ids'],groups)
                for oid,_,mask in regions:
                    masks[lookup[oid],t]=resize_occupancy(mask)
                    known[lookup[oid],t]=bool(mask.any())
        m=torch.from_numpy(masks).to(self.device);v=torch.from_numpy(known).to(self.device)
        features=mask_feature_targets(z[0].float(),m,v)
        geometry=observed_geometry(m,v)
        features['masks']=F.adaptive_avg_pool2d(m.flatten(0,1)[:,None],(8,12)).reshape(len(groups),len(times),8,12)
        target.update(features);target.update(geometry)
        target['object_roles']=[g['role'] for g in groups]
        return target

    @torch.no_grad()
    def prepare(self,sample,z,with_actions=True):
        info=sample['_info'];ep=info['demo'];h,hi=self.human(ep)
        pack={'human':h,'human_target':self.targets(ep,'human',hi,h),'human_indices':hi,'robots':[],
              'progress_valid':False,'progress_target':0.,'actions':None}
        if self.cfg.get('local_rgb_enabled',False):
            from round_local_rgb import h2r_sources
            # Select by the actual (possibly counterfactual) demonstration ID.
            # Stage C only retains human descriptors: robot future teacher RGB
            # cannot accidentally be selected in validation or inference.
            sources=h2r_sources(self.rows[ep],self.base,self.label(ep),0)
            sample['local_rgb_sources']={'human':sources['human']}
            pack['local_rgb_sources']=sample['local_rgb_sources']
        video_indices=sample['robot_source_indices']
        # Native time indices may repeat at the start. Remove repeat observations.
        chosen=[];seen=set()
        for j in range(7):
            frame=int(video_indices[j*4])
            if frame not in seen:chosen.append(j);seen.add(frame)
        ri=[int(video_indices[j*4]) for j in chosen]
        views=3 if sample['dataset']=='H2R_SIM' else 1
        chunks=z[:,:,:7].split(z.shape[-1]//views,dim=-1)
        for v,view in enumerate(chunks):
            observed=view[:,:,chosen].detach()
            if views==1:
                target=self.targets(sample['episode'],'robot',ri,observed)
            else:
                folder=self.root/sample['episode'];receipt=json.loads((folder/'receipt.json').read_text())
                if self.cfg.get('round20261105_full_cohort',False):
                    # The canonical collection stores measured gripper state
                    # on the original control timeline. Historical receipts
                    # may mention sidecars that are not part of this release.
                    aperture=self.simulation_gripper_opening(folder,receipt,ri)
                elif receipt.get('frame_labels_sha256'):
                    labels_path=self.checked_path(folder/'frame_labels.npz',receipt['frame_labels_sha256'])
                    with np.load(labels_path,allow_pickle=False) as labels:
                        aperture=labels['gripper_opening_m'][ri].astype(np.float32)/.08
                else:raise ValueError('Legacy simulation source has no verified frame labels')
                target={'gripper_state':torch.from_numpy(np.clip(aperture,0,1)).to(self.device),
                        'gripper_valid':torch.from_numpy(np.isfinite(aperture)).to(self.device),
                        'state_meaning':'measured_opening_fraction_per_arm_not_command_or_contact'}
            pack['robots'].append({'observed':observed,'target':target,'view':v+1,'actors':2 if views==3 else 1})
        if views==3 and with_actions:
            window=action_window(self.root/sample['episode'],int(video_indices[24]),int(video_indices[-1]),verify=True)
            pack['actions']={k:torch.from_numpy(window[k]).to(self.device)[None] for k in ('actions','action_seconds','action_valid','current_state')}
        elif views==1 and info['demo']==sample['episode']:
            provenance=self.label(ep)['progress_source']
            native={int(m['source_frame']):m for m in self.label(ep)['progress']['candidate']['matches']}
            frame=int(video_indices[24]);match=native.get(frame)
            pack['progress_valid']=(match is not None and provenance.get('frame_count')==self.rows[ep]['frames'] and
                provenance.get('pairing')=='same original frame in native H&R episode' and 0<=match['progress']<=1)
            if pack['progress_valid']:pack['progress_target']=float(match['progress'])
        pack['view_count']=views
        return pack

    def simulation_gripper_opening(self,folder,receipt,video_frames):
        """Read measured arm openings at each camera frame's control index."""
        path=self.checked_path(folder/'trajectory.npz',receipt['trajectory_sha256'])
        with np.load(path,allow_pickle=False) as trajectory:
            indices=trajectory['video_control_index'][video_frames]
            return trajectory['observation_gripper_opening_m'][indices].astype(np.float32)/.08
