"""Launch the full Stage C recipe from a JSON config; --dry-run never starts a GPU job."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def launch_plan(cfg,runtime_root,python=sys.executable,*,entry_path=None):
    root=Path(runtime_root).resolve()
    if cfg.get('schema')!='round20261105_stage_C_launch_v1' or not cfg.get('round20261105_full_cohort'):
        raise ValueError('Stage C launcher requires the explicit current full-cohort recipe')
    if (cfg['world_size'],cfg['microbatch_size'],cfg['gradient_accumulation'],cfg['effective_batch'])!=(8,1,1,8):
        raise ValueError('The Stage C recipe uses eight ranks and global batch 8')
    reduced=cfg.get('budget_profile')=='reduced_20261106'
    budget=10000 if reduced else 40000
    if (cfg['updates'],cfg['checkpoint_interval'],cfg['seed'],cfg['auxiliary_only_bootstrap_updates'])!=(budget,2000,61110201,100):
        raise ValueError('Stage C budget, seed or auxiliary bootstrap differs from the locked first round')
    variant=cfg.get('variant','00')
    if reduced and variant not in ('00','C1'):
        raise ValueError('Only 00 and C1 have active Stage C runs in the reduced scope')
    if variant=='C1' and (cfg.get('dedicated_pretrained') or cfg.get('readout_supervision',True)):
        raise ValueError('C1 must skip Stage B and disable all five readout losses')
    if variant=='00' and not cfg.get('dedicated_pretrained'):
        raise ValueError('00 requires its own verified Stage B output')
    if cfg['simulation_microbatch_fraction']!=.5 or cfg['two_cube_fraction_within_H2R']!=.5:
        raise ValueError('Stage C requires half simulation and half-two-cube within H2R')
    devices=cfg['cuda_visible_devices'].split(',')
    if len(devices)!=8 or len(set(devices))!=8:
        raise ValueError('Stage C needs eight distinct visible GPU identifiers')
    def path(value):
        p=Path(value)
        return str(p if p.is_absolute() else root/p)
    entry=Path(entry_path).resolve() if entry_path else Path(__file__).resolve().parent/'train_icl_joint_c10.py'
    command=[str(python),'-m','torch.distributed.run','--standalone','--nproc-per-node','8',str(entry),
        '--arm',cfg['arm'],'--checkpoint',path(cfg['stage_A_checkpoint']),
        '--sim-manifest',path(cfg['simulation_manifest']),
        '--output',path(cfg['output']),'--ckpt-dir',path(cfg['checkpoint_directory'])]
    if cfg.get('dedicated_pretrained'):
        command.extend(['--dedicated-pretrained',path(cfg['dedicated_pretrained'])])
    if variant=='C1':command.append('--no-readout-supervision')
    if reduced:command.extend(['--budget-profile','reduced_20261106'])
    flags={'steps':'updates','micro':'microbatch_size','accum':'gradient_accumulation',
        'two-cube-fraction':'two_cube_fraction_within_H2R','lr-c':'c_learning_rate',
        'lr-lora':'lora_learning_rate','lr-aux':'aux_learning_rate','warmup':'warmup_updates',
        'min-lr-ratio':'minimum_lr_ratio','val-interval':'validation_interval',
        'ckpt-interval':'checkpoint_interval','val-batch':'validation_batch',
        'val-timestep-positions':'validation_timestep_positions','seed':'seed',
        'bootstrap-updates':'auxiliary_only_bootstrap_updates'}
    for flag,key in flags.items():command.extend(['--'+flag,str(cfg[key])])
    if cfg.get('simulation_validation_manifest'):
        command.extend(['--sim-val-manifest',path(cfg['simulation_validation_manifest'])])
    environment=dict(IWAM_ROOT=str(root),IWAM_CENSUS=path(cfg['census']),
                     IWAM_FLOW_MATCH=path(cfg['flow_match']),CUDA_VISIBLE_DEVICES=cfg['cuda_visible_devices'])
    return dict(command=command,environment=environment,cwd=str(root),
                effective_batch=8,optimizer_updates=budget,checkpoint_interval=2000,variant=variant)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'configs/round20261106/stage_C_00.json'))
    parser.add_argument('--runtime-root',required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    plan=launch_plan(cfg,args.runtime_root)
    print(json.dumps(dict(dry_run=args.dry_run,**plan),indent=2),flush=True)
    if args.dry_run:return
    # Enforce the intended new lineage before torchrun creates any worker/GPU
    # contexts. The trainer itself performs complete data-readiness gates.
    import torch
    checkpoint=next(plan['command'][i+1] for i,value in enumerate(plan['command']) if value=='--checkpoint')
    source=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    if not source['config'].get('round20261105_full_cohort') or 'joint' in source:
        raise ValueError('This launcher must start from this round\'s complete Stage A checkpoint')
    if int(source['step'])!=9274 or int(source['config'].get('source_step',-1))!=0:
        raise ValueError('Stage C must fork from the completed official-initialized 9274-update Stage A')
    del source
    environment=dict(os.environ,**plan['environment'])
    subprocess.run(plan['command'],env=environment,cwd=plan['cwd'],check=True)


if __name__=='__main__':main()
