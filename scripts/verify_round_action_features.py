"""Verify the entire frozen feature cohort and real native-label head updates."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/frozen_wm_action'))
from action_head import NativeActionHead
from training_data import sequence,statistics,losses
from round20261105_holdouts import filter_holdouts


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main(args):
    root,out=Path(args.root),Path(args.features);torch.set_num_threads(2)
    h=json.loads((root/'data/progress_q_h2r/manifest.json').read_text())['records']
    h,_=filter_holdouts([r for r in h if r['split'] in ('train','validation')],stage='D',source='H2R')
    s=[]
    for name in ('stage_C_sim_manifest.json','stage_C_sim_validation_manifest.json'):
        s+=json.loads((root/'data/round20261105'/name).read_text())['samples']
    expected={'h2r_'+r['episode_id']:(r['split'],r['source_sha256']) for r in h}
    expected.update({'sim_'+r['trajectory_sha256']:(r['split'],r['trajectory_sha256']) for r in s})
    files={p.stem:p for p in (out/'features').glob('*.pt')}
    if set(files)!=set(expected):raise ValueError('Feature cohort differs from the exact input manifests')
    examples={};identities=set()
    for key,path in files.items():
        receipt=json.loads(path.with_suffix('.json').read_text())
        if sha(path)!=receipt['sha256']:raise ValueError('Corrupt feature cache: '+key)
        packet=torch.load(path,map_location='cpu',weights_only=False)
        if not packet['observed_only'] or packet.get('future_rgb_used',True):raise ValueError('Future input is forbidden')
        if (packet['split'],packet['source_sha256'])!=expected[key]:raise ValueError('Feature split/source changed')
        identities.add((packet['base_step'],packet['base_sha256']))
        anchors=[r['control_index'] for r in packet['rows']]
        if not anchors or anchors[0]!=0 or any(b<a for a,b in zip(anchors,anchors[1:])):
            raise ValueError('Feature anchors must cover causal reset and preserve native ordering')
        for row in packet['rows']:
            if 'latent_end' in row and row['latent_end']>row['control_index']:raise ValueError('Future H2R latent used')
            if 'video_frame' in row and int(packet['labels']['video_control_index'][row['video_frame']])!=row['control_index']:
                raise ValueError('Simulation video/control identity mismatch')
        if packet['split']=='train' and packet['domain'] not in examples:examples[packet['domain']]=packet
    if len(identities)!=1 or set(examples)!={'h2r','simulation'}:raise ValueError('Mixed WM variants or missing native domain')
    packets=[examples[d] for d in ('h2r','simulation')];stats=statistics(packets)
    items=[sequence(p,0,2,stats) for p in packets];batch={k:torch.stack([x[k] for x in items]) for k in items[0]}
    results=[]
    for variant in ('H0','H3P'):
        torch.manual_seed(61110201);model=NativeActionHead(variant=variant);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        loss,parts=losses(model(batch),batch)
        if not torch.isfinite(loss):raise ValueError('Nonfinite action-head loss')
        loss.backward();opt.step();blob=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict()),blob);blob.seek(0)
        saved=torch.load(blob,weights_only=False);other=NativeActionHead(variant=variant);other.load_state_dict(saved['model'])
        other_opt=torch.optim.AdamW(other.parameters(),lr=1e-4);other_opt.load_state_dict(saved['optimizer'])
        for m,o in ((model,opt),(other,other_opt)):
            o.zero_grad(set_to_none=True);v,_=losses(m(batch),batch);v.backward();o.step()
        difference=max(float((a-b).abs().max()) for a,b in zip(model.parameters(),other.parameters()))
        if difference!=0:raise ValueError('Action optimizer resume differs on the next update')
        results.append(dict(variant=variant,parameters=sum(p.numel() for p in model.parameters()),
                            restore_next_update_max_error=difference,loss=float(loss.detach())))
    base_step,base_sha=next(iter(identities))
    contract=dict(all_passed=True,formal_result=False,base_step=base_step,base_sha256=base_sha,
        tested_domains=['h2r','simulation'],variants=results,unix=time.time())
    (out/'HEAD_CONTRACT_VERIFIED.json').write_text(json.dumps(contract,indent=2)+'\n')
    (out/'ALL_FEATURES_COMPLETE.json').write_text(json.dumps(dict(complete=True,h2r=len(h),simulation=len(s),
        base_step=base_step,base_sha256=base_sha,source_episode_count=len(expected),observed_only=True,unix=time.time()),indent=2)+'\n')
    print(json.dumps(dict(all_passed=True,h2r=len(h),simulation=len(s),base_step=base_step)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--features',required=True)
    main(p.parse_args())
