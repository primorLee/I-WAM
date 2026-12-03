"""Train copied Wan control + LoRA from official weights or a verified resume."""
import argparse,contextlib,datetime,gc,hashlib,importlib.util,json,os,random,signal,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.optim import ZeroRedundancyOptimizer
from copied_c_checkpoint_codec import digest_file
from qc_token_lora_modules import TokenOnlyJoint,token_only_control,lora_state,self_test
from qc_token_lora_data import H2RTokenData
from qc_token_rh20t_data import RH20TTokenData
from wan5b_native_weights import load_base,make_native_vae,encode_native_text
from wan5b_long_demo_microbatch import Wan5BMicrobatchRelationRGBControl
from qc_full_data_cache import FrozenInputCache
from qc_fast_checkpoint import install as install_fast_checkpoint
from qc_async_checkpoint import AsyncFullCheckpointWriter,frozen_cpu_copy,zero_optimizer_snapshot
from qc_resume_ledger import archive_unsaved_metrics
from qc_ready_training_pool import ReadyTrainingPool
from qc_cached512_data import Cached512H2R,Cached512RH20T
from qc_cached512_modules import CachedTokenOnly
from qc_interaction_loss_contract import validate_anchor_removal,loss_contract
from qc_input_pipeline import OrderedCPUInputPrefetch,move_cached_sample,encode_robot_latents
from wan5b_vace_control import token_timesteps
from wan5b_sketch_objective import flow_batch
from wan5b_region_loss import weighted_flow_error
from progress_relation512_cache import load_model
from qc_rank_workload import (rank_batches,sample_counter,backward_scale,
                              local_metric_sums,validate_transition,workload_contract)
from qc_stage_a_bootstrap import (official_bootstrap,learning_rate_factor,optimizer_groups,
    parameter_probes,audit_official_control,official_source_receipt,freeze_vae,validate_gradient_norm)

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False));tmp.replace(path)

def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu());torch.cuda.set_rng_state(s['cuda'].cpu())
def canonical_q(name):return name.replace('backbone.model.model.layer.','backbone.model.layer.',1)
def restore_q_weights(q,state):
    values={canonical_q(n):v for n,v in state.items()}
    # Vocabulary buffers are installed dynamically upstream. Preserve the exact
    # saved head, even though this run only consumes its 512-D pair features.
    for field in ('W','alpha'):
        value=values['vocab_head.'+field]
        setattr(q.vocab_head,field,torch.empty_like(value,device=q.vocab_head.logit_scale.device))
    q.load_state_dict(values,strict=True)
def model_hash(module):
    h=hashlib.sha256()
    for name,p in module.state_dict().items():h.update(name.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def restore_q_optimizer(optimizer,names,cp):
    if 'q_optimizer' not in cp:return dict(restored=0,total=len(names))
    old=cp['q_optimizer'];ids=[i for g in old['param_groups'] for i in g['params']]
    assert len(ids)==len(cp['q_trainable_names'])
    old_by_name={canonical_q(n):old['state'].get(i) for n,i in zip(cp['q_trainable_names'],ids)}
    state=optimizer.state_dict();new_ids=[i for g in state['param_groups'] for i in g['params']];restored=0
    for n,i in zip(names,new_ids):
        if old_by_name.get(n) is not None:state['state'][i]=old_by_name[n];restored+=1
    optimizer.load_state_dict(state);return dict(restored=restored,total=len(names),mapped_by_name=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--limit-new-updates',type=int)
    p.add_argument('--workload-preflight-steps',type=int);p.add_argument('--workload-preflight-dir')
    p.add_argument('--workload-preflight-latent-cache')
    p.add_argument('--workload-preflight-save-at',type=int)
    p.add_argument('--workload-preflight-resume')
    args=p.parse_args()
    if (args.workload_preflight_save_at is not None or args.workload_preflight_resume) and args.workload_preflight_steps is None:
        p.error('Temporary checkpoint validation is allowed only in workload preflight mode')
    cfg=json.loads(Path(args.config).read_text())
    # Relative paths in the config resolve against IWAM_ROOT (default: the config's project_root).
    root=Path(os.environ.get('IWAM_ROOT',cfg['project_root']));os.chdir(root)
    root=root.resolve()
    from_official=official_bootstrap(cfg)
    cached512=cfg.get('cached_interaction_tokens',False)
    fast_inputs=cached512 and os.environ.get('IWAM_INPUT_PIPELINE')!='baseline'
    input_runtime_path=root/cfg['output_dir']/'input_pipeline_runtime.json'
    input_runtime=json.loads(input_runtime_path.read_text()) if input_runtime_path.exists() else {}
    if input_runtime:
        assert input_runtime['config_sha256']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        assert input_runtime['verified'] and input_runtime['version']=='cpu_lookahead_exact_windows_v1'
    vae_encode_batch=int(os.environ.get('IWAM_VAE_ENCODE_BATCH',str(input_runtime.get('vae_encode_batch',1)))) if fast_inputs else 1
    assert vae_encode_batch in (1,2,3)
    prefetcher=None
    install_fast_checkpoint()
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    sizes=rank_batches(cfg);local_batch=sizes[rank]
    assert world==cfg['world_size'] and world in (4,8) and cfg['effective_batch']==24
    assert cfg['microbatch_size']==3 and sum(sizes)*cfg['gradient_accumulation']==24
    if world==4:
        assert list(sizes)==[3]*4 and cfg['gradient_accumulation']==2
        assert cfg['physical_gpu_ids']==[0,1,2,3]
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
    else:assert cfg['gradient_accumulation']==1
    assert cfg['dino_frozen'] and not cfg['future_completion_video_enabled']
    assert not cfg['full_demo_rgb_enabled'] or cfg.get('local_rgb_enabled'), 'Only the masked local RGB path is supported'
    if cfg.get('round20261105_full_cohort'):
        from round_training_readiness import enforce_full_readiness
        enforce_full_readiness(cfg,'A',root/cfg['output_dir'])
    torch.cuda.set_device(local);torch.set_num_threads(2);dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=60))
    training_run=root/cfg['output_dir'];preflight=args.workload_preflight_steps is not None
    run=training_run
    if preflight:
        assert 1<=args.workload_preflight_steps<=5 and args.workload_preflight_dir
        run=Path(args.workload_preflight_dir).resolve()
        assert run.is_relative_to((root/'preflight').resolve())
        assert run!=training_run.resolve() and (training_run/'HOLD_TRAINING').exists()
    else:assert args.workload_preflight_latent_cache is None
    if args.workload_preflight_latent_cache:
        cache_override=Path(args.workload_preflight_latent_cache).resolve()
        assert preflight and cache_override.is_relative_to(run.resolve())
        # Normalize the effective temporary config before validating a resume.
        cfg['latent_cache']=str(cache_override)
    run.mkdir(parents=True,exist_ok=True)
    code_snapshot=os.environ.get('IWAM_CODE_SNAPSHOT',str(run/'code_snapshot.tar.gz'))
    import fcntl
    lock=(run/f'rank{rank}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    random.seed(cfg['seed']+rank);np.random.seed(cfg['seed']+rank);torch.manual_seed(cfg['seed'])
    device=torch.device('cuda',local);step=cfg['source_step'];updates=0;stop=False
    def signal_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGUSR1,signal_stop)
    def status(phase,**kw):
        value=dict(phase=phase,rank=rank,pid=os.getpid(),step=step,new_updates=updates,
            target_step=cfg['source_step']+cfg['additional_steps'],target_new_updates=cfg['additional_steps'],updated_unix=time.time(),
            rank_microbatch=local_batch,rank_microbatch_sizes=list(sizes),world_size=world,
            physical_gpu_ids=cfg.get('physical_gpu_ids',list(range(world))),
            gradient_accumulation=cfg['gradient_accumulation'],workload_preflight=preflight,
            teacher_anchor_weight=cfg.get('teacher_anchor_weight',.25),**kw)
        atomic_json(run/f'status_rank{rank}.json',value)
        if rank==0:atomic_json(run/'status.json',value);print(json.dumps(value),flush=True)
    try:
        status('loading_verified_source')
        checkpoint_root=training_run
        source=training_run/'latest.pt';resume=source.exists()
        if args.workload_preflight_resume:
            source=Path(args.workload_preflight_resume).resolve()
            if not preflight or source.parent!=run.resolve() or not source.is_file():
                raise ValueError('Preflight resume must use a complete checkpoint inside its own temporary directory')
            checkpoint_root=run;resume=True
        bootstrap=from_official and not resume
        loaded_sha256=cfg['source_checkpoint_sha256']
        if bootstrap:
            source=None
            cp={}
        elif not resume:
            source=Path(cfg['source_checkpoint'])
            verified=source.with_suffix('.json')
            assert verified.exists() and json.loads(verified.read_text())['sha256']==cfg['source_checkpoint_sha256']
            if rank==0:assert digest_file(source)==cfg['source_checkpoint_sha256']
            dist.barrier()
        if not bootstrap:
            cp=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
            assert all(k in cp for k in ('control','q','optimizer','q_optimizer','step'))
        if resume:
            assert cp['schema']==cfg['schema']
            if cp['config']!=cfg:
                if cp['config'].get('cached_interaction_tokens') and cached512:
                    changed={k for k in set(cp['config'])|set(cfg) if cp['config'].get(k)!=cfg.get(k)}
                    if changed=={'teacher_anchor_weight'}:
                        transition=validate_anchor_removal(cp['config'],cfg,
                            json.loads((training_run/'interaction_loss_transition.json').read_text()),cp['step'])
                    else:
                        transition=validate_transition(cp['config'],cfg,
                            json.loads((training_run/'rank_workload_transition.json').read_text()),cp['step'])
                else:
                    transition=json.loads((training_run/'cached512_transition.json').read_text())
                    def config_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
                    assert cached512 and not cp['config'].get('cached_interaction_tokens')
                    assert transition['source_step']==cp['step']
                    assert transition['old_config_sha256']==config_sha(cp['config']) and transition['new_config_sha256']==config_sha(cfg)
                    allowed={'cached_interaction_tokens','q_learning_rate','interaction_supervision','missing_contact_policy','sampling_policy'}
                    assert {k for k in set(cfg)|set(cp['config']) if cfg.get(k)!=cp['config'].get(k)}<=allowed
            receipt=json.loads((checkpoint_root/f"qc_step{cp['step']:06d}.json").read_text())
            completed=Path(receipt['path'])
            assert receipt['complete'] and completed.parent.resolve()==checkpoint_root.resolve()
            assert completed.stat().st_size==receipt['bytes'] and os.path.samefile(source,completed)
            if rank==0:assert digest_file(completed)==receipt['sha256']
            if cp['config']!=cfg:assert transition['source_checkpoint_sha256']==receipt['sha256']
            dist.barrier();source=completed;loaded_sha256=receipt['sha256']
            updates=cp['new_updates']
            assert cp['sampler_counter']==cfg.get('source_sampler_counter',0)+updates*cfg['effective_batch']
            if rank==0 and not preflight:atomic_json(run/'resume_ledger.json',archive_unsaved_metrics(run,cp['step']))
            dist.barrier()
        elif not bootstrap:assert cp['step']==cfg['source_step']
        step=cp.get('step',0);initial_updates=updates;restore_joint='lora' in cp
        restored_step=step
        sampler_offset=cfg.get('source_sampler_counter',0)
        data=(Cached512H2R if cached512 else H2RTokenData)(cfg)
        rh20t=(Cached512RH20T if cached512 else RH20TTokenData)(cfg)
        if cached512:
            current_policy=rh20t.alignment_policy_contract
            old_policy=cp.get('alignment_supervision_policy')
            if not bootstrap and current_policy['version']!='legacy_hard_margin' and old_policy!=current_policy:
                transition=json.loads((training_run/'alignment_policy_transition.json').read_text())
                assert transition['source_step']==cp['step'] and transition['source_checkpoint_sha256']==loaded_sha256
                assert transition['new_policy']==current_policy
                assert transition['old_policy']==old_policy
        assert rh20t.records['train'] and rh20t.records['validation'], 'RH20T stage must have held-out, verified inputs'
        data.summary['rh20t']=rh20t.summary
        if rank==0:
            atomic_json(run/'config.json',cfg);atomic_json(run/'data_version.json',data.summary)
            atomic_json(run/'source_lineage.json',dict(checkpoint=str(source) if source else None,step=step,sha256=loaded_sha256,
                original_source_checkpoint_sha256=cfg['source_checkpoint_sha256'],
                forked_objective=cached512,new_lora_zero_effect=not restore_joint,trainable_q='none_cached_512_input' if cached512 else 'post_DINO_only',
                full_joint_resume=restore_joint,sampler_policy='full_manifest_epoch_shuffle_after_scope_expansion',
                official_wan_bootstrap=bootstrap,optimizer_state_restored=not bootstrap,
                offline_aligner_frozen=True,teacher_labels_are_pseudo=True))
            atomic_json(run/'rank_workload_contract.json',workload_contract(cfg))
            if cached512:atomic_json(run/'interaction_loss_contract.json',loss_contract(cfg))
            # self_test seeds torch internally. Keep the configured seed for
            # the fresh C projection and LoRA initialization on every rank.
            with torch.random.fork_rng(devices=[local]):
                module_contract=self_test()
            atomic_json(run/'module_contract_test.json',module_contract)
        status('loading_Wan_C_Q_and_LoRA')
        textfile=root/'cache/qc_token_text.pt';textfile.parent.mkdir(exist_ok=True,parents=True)
        if rank==0 and not textfile.exists():torch.save(encode_native_text(cfg,[cfg['prompt']])[cfg['prompt']],textfile)
        dist.barrier();text=torch.load(textfile,map_location=device,weights_only=True)
        controlcfg=json.loads(Path(cfg['control_config']).read_text())
        control=Wan5BMicrobatchRelationRGBControl(load_base(cfg),**controlcfg['control'])
        if bootstrap:
            if rank==0:
                atomic_json(run/'official_initialization.json',dict(
                    **audit_official_control(control),official_source=official_source_receipt(cfg)))
            dist.barrier()
        else:
            missing,unexpected=control.load_state_dict(cp['control'],strict=False)
            assert not unexpected and all(n.startswith('base.') for n in missing)
        control.to(device)
        q=None;legacy_q={}
        if cached512:
            model=CachedTokenOnly(control,cfg['lora_rank'],cfg['lora_alpha'],
                                  teacher_anchor_weight=cfg.get('teacher_anchor_weight',.25)).to(device).train()
            legacy_q={k:cp.get(k,[] if k=='q_trainable_names' else {}) for k in ('q','q_optimizer','q_trainable_names')}
            if 'cached512_reference_projection' in cp:model.reference_projection.load_state_dict(cp['cached512_reference_projection'])
        else:
            qcfg=json.loads(Path(cfg['q_config']).read_text());q=load_model(qcfg,device)
            restore_q_weights(q,cp['q'])
            model=TokenOnlyJoint(control,q,cfg['lora_rank'],cfg['lora_alpha']).to(device).train()
        if restore_joint:
            values=dict(model.base.named_parameters());assert set(cp['lora'])=={n for n in values if '.lora_' in n}
            with torch.no_grad():
                for n,v in cp['lora'].items():values[n].copy_(v)
        groups=optimizer_groups(model,control,cfg,q)
        assert sum(p.numel() for k in ('c','projection') for p in groups.get(k,[]))==controlcfg['C_parameters']
        optimizers={k:torch.optim.AdamW(v,lr=cfg[k+'_learning_rate'],weight_decay=cfg['weight_decay'],fused=True) for k,v in groups.items()}
        if cfg.get('shard_c_optimizer'):
            optimizers['c']=ZeroRedundancyOptimizer(groups['c'],optimizer_class=torch.optim.AdamW,
                lr=cfg['c_learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
        if not bootstrap:optimizers['c'].load_state_dict(cp['optimizer'])
        if not bootstrap and 'projection' in optimizers:optimizers['projection'].load_state_dict(cp['projection_optimizer'])
        q_restore=dict(active=False,reason='fixed_cached_512_tokens') if cached512 else restore_q_optimizer(optimizers['q'],model.q_trainable_names,cp)
        if restore_joint:optimizers['lora'].load_state_dict(cp['lora_optimizer'])
        # ZeRO's checkpoint loader keeps scalar step counters on CPU. Fused
        # AdamW requires them on the same GPU as the local moment shard.
        for optimizer in optimizers.values():
            local_optimizer=getattr(optimizer,'optim',optimizer)
            for parameter,state in local_optimizer.state.items():
                for name,value in state.items():
                    if isinstance(value,torch.Tensor):state[name]=value.to(parameter.device)
        rng_rank=rank
        if resume and cp['config']['world_size']!=world:
            assert transition['kind']=='eight_to_four'
            rng_rank=transition['rng_source_ranks'][rank]
        old_rng=cp['ranks'][rng_rank]['rng'] if restore_joint else None
        if rank==0 and not preflight and not bootstrap and cp['config']['world_size']!=world:
            atomic_json(run/'world_size_resume.json',dict(source_step=step,source_sha256=loaded_sha256,
                old_world_size=cp['config']['world_size'],new_world_size=world,
                physical_gpu_ids=cfg['physical_gpu_ids'],rng_source_ranks=transition['rng_source_ranks'],
                consolidated_optimizer_repartitioned=True,global_batch_preserved=24,
                sampler_counter=cp['sampler_counter'],warmup_not_restarted=True,
                bitwise_equivalence_to_old_eight_rank_trajectory_not_claimed=True))
        ready_checkpoint=cp.get('active_training_pool')
        if ready_checkpoint and not resume and cfg.get('rebuild_ready_pool_on_root_change',False):
            # A restored source checkpoint points to the previous project root's
            # pool files and manifests. Rebuild only the input catalog while
            # retaining the saved parameters, optimizer states and RNG.
            if rank==0:
                atomic_json(run/'input_pool_migration.json',dict(
                    source_checkpoint=str(source),source_step=step,previous_pool=ready_checkpoint,
                    replacement='verified cache pool under the new project root',
                    sampler_counter_preserved=sampler_offset,rng_states_preserved=True,
                    source_splits_preserved=True,optimizer_states_preserved=True))
            ready_checkpoint=None
        del cp;gc.collect();torch.cuda.empty_cache()
        frozen_hash=None if cached512 else model_hash(q.backbone)
        if rank==0:atomic_json(run/'trainable_parameters.json',dict(counts={k:sum(p.numel() for p in v) for k,v in groups.items()},
            q_trainable_names=[] if cached512 else model.q_trainable_names,dino_frozen_sha256=frozen_hash,q_optimizer=q_restore,lora_modules=model.lora_modules,
            learning_rates={k:cfg[k+'_learning_rate'] for k in groups},
            projection_separate_optimizer='projection' in groups,
            wan_original_weights_frozen=all(not p.requires_grad for n,p in model.base.named_parameters() if '.lora_' not in n),
            cached512_input=cached512,visual_Q_loaded=not cached512,interaction_supervision=cfg.get('interaction_supervision','live_Q')))
        network=DDP(model,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True,find_unused_parameters=True)
        vae=make_native_vae(cfg)
        vae_contract=freeze_vae(vae)
        if rank==0:atomic_json(run/'frozen_vae.json',vae_contract)
        spec=importlib.util.spec_from_file_location('qc_flow',os.environ.get('IWAM_FLOW_MATCH',cfg.get('flow_match',root/'third_party/diffsynth_flow_match.py')))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        schedule=module.FlowMatchScheduler('Wan');schedule.set_timesteps(1000,training=True)
        if old_rng:restore_rng(old_rng)
        else:torch.manual_seed(cfg['seed']+rank)
        inputs=FrozenInputCache(cfg,device,rank,run)
        full_rows=[(data,row) for row in data.records['train']]+[(rh20t,row) for row in rh20t.records['train']]
        pool=ReadyTrainingPool(cfg,training_run,full_rows,ready_checkpoint)
        inputs.forbid_gpu_preparation=pool.enabled
        if cached512:assert pool.enabled,'Cached-token training must never fall back to GPU preprocessing'
        data.summary['active_training_pool']=pool.state
        if rank==0 and pool.enabled:
            atomic_json(run/'active_training_pool.json',dict(step=step,sampler_counter=sampler_offset+updates*cfg['effective_batch'],**pool.state))
            atomic_json(run/'data_version.json',data.summary)
            lineage=json.loads((run/'source_lineage.json').read_text())
            lineage.update(sampler_policy='ready_input_pool_epoch_shuffle',active_training_pool=pool.state,
                           sampling_policy_changed=ready_checkpoint is None,
                           training_budget_and_optimizer_state_preserved=True)
            atomic_json(run/'source_lineage.json',lineage)
        orders={}
        writer=None
        if rank==0 and not preflight:
            from torch.utils.tensorboard import SummaryWriter
            writer=SummaryWriter(str(run/'tensorboard'/'qc_token_lora'),purge_step=step+1 if resume else None)
            writer.add_custom_scalars({'Joint training':{'Loss':['Multiline',['train/video_flow','validation/video_flow']],
                'Interaction supervision':['Multiline',['train/token_alignment','validation/token_alignment']],
                'RH20T aligned samples':['Multiline',['train/rh20t_supervision_fraction']],
                'Learning rates':['Multiline',['train/lr_c','train/lr_lora']+(['train/lr_projection'] if 'projection' in groups else []) if cached512 else ['train/lr_c','train/lr_q','train/lr_lora']]}})
        latent_dir=Path(cfg['latent_cache']);latent_dir.mkdir(parents=True,exist_ok=True)
        @torch.no_grad()
        def encode_sample(sample,latent=None,validation=False):
            key=hashlib.sha256(json.dumps([sample['source_sha256'],sample['robot_source_indices'],cfg['height'],cfg['width'],
                'Wan2.2-48-1shistory-4sfuture-v1']).encode()).hexdigest();file=latent_dir/(key+'.pt')
            if latent is not None:z=latent
            elif sample.get('robot_latent') is not None:z=sample['robot_latent'].to(device)
            elif file.exists():z=torch.load(file,map_location=device,weights_only=True)
            else:
                pixels=torch.from_numpy(sample['robot_rgb']).permute(3,0,1,2).to(device).float()/127.5-1
                with torch.autocast('cuda',dtype=torch.bfloat16):z=torch.stack(vae.encode([pixels])).detach()
                del pixels
                assert z.shape==(1,48,31,cfg['height']//16,cfg['width']//16)
                tmp=file.with_name(file.name+f'.{os.getpid()}.tmp');torch.save(z.cpu(),tmp);tmp.replace(file)
            anchor=z[:,:,:7].contiguous();condition=token_only_control(anchor,z.shape)
            if cfg.get('local_rgb_enabled'):
                from round_local_rgb import encode_local_rgb_condition
                local_update=updates if validation else updates+1
                condition,audit=encode_local_rgb_condition(sample,vae,cfg,device,z.shape,
                    local_update,validation=validation,anchor=anchor,stage='A')
                inspection=run/'local_rgb_inspection'/f'update{local_update:06d}'
                if rank==0 and not validation and local_update in (1,1500) and not inspection.with_suffix('.json').exists():
                    from round_local_rgb import prepare_local_rgb,write_local_rgb_audit
                    prepared,inspection_audit=prepare_local_rgb(sample,cfg,local_update,stage='A')
                    write_local_rgb_audit(inspection,prepared,inspection_audit)
                with (run/f'local_rgb_audit_rank{rank}.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(update=local_update,validation=validation,episode=sample['episode'],**audit))+'\n')
            if sample['contact'] is None:weights=torch.ones((1,1,*z.shape[2:]),device=device)
            else:
                heat=torch.from_numpy(sample['contact']).to(device)[None,None]
                weights=1+cfg['contact_weight']*F.interpolate(heat,size=z.shape[2:],mode='trilinear',align_corners=False)
            return z,anchor,condition,weights
        def sample_row(update,micro,item,sample_device=None,sampler_rng=None,defer_record=False):
            counter=sample_counter(cfg,rank,update,micro,item)
            n=len(pool.rows);epoch,idx=divmod(counter,n)
            if epoch not in orders:
                orders.clear();orders[epoch]=np.random.default_rng(cfg['seed']+epoch).permutation(n)
            order=orders[epoch]
            for offset in range(40):
                current,row=pool.rows[int(order[(idx+offset)%n])]
                domain='RH20T' if current is rh20t else 'H2R'
                start=None
                try:
                    if pool.enabled:
                        assert row['_ready_pool_input']['split']=='train'
                    else:inputs.ensure(domain,row)
                    generator=random if sampler_rng is None else sampler_rng
                    start=generator.randrange(len(row['eligible_origins'])) if current is rh20t else generator.randint(0,max(0,row['frames']-1-round(4*row['estimated_source_fps'])))
                    sample=current.load(row,start,device if sample_device is None else sample_device)
                    record=dict(update=update,counter=counter,epoch=epoch,dataset=domain,episode=sample['episode'],start=sample['start'],
                            teacher_feature_sha256=sample['teacher_feature_sha256'],alignment_label_sha256=sample.get('alignment_label_sha256'),replacement_offset=offset,
                            alignment_policy_version=sample.get('alignment_policy_version'),alignment_policy_sha256=sample.get('alignment_policy_sha256'),
                            aligned_frame_pairs=len(sample.get('frame_pairs',[])),
                            ready_pool_sha256=pool.state['sha256'] if pool.enabled else None)
                    if defer_record:sample['_sampling_record']=record
                    else:
                        with (run/f'sampled_episodes_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                    return sample
                except ValueError as e:
                    with (run/f'sampling_rejections_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(dict(episode=row.get('episode_id',row.get('pair_id')),start=start,error=str(e)))+'\n')
                    if cfg.get('round20261105_full_cohort'):
                        raise RuntimeError('A required full-cohort window failed; do not replace or drop episode '+str(row.get('episode_id',row.get('pair_id')))) from e
            raise RuntimeError('Forty real windows failed integrity/region checks')
        def loss_on(sample,validation=False):
            samples=sample if isinstance(sample,list) else [sample]
            vae_stats={}
            if fast_inputs:
                latents,vae_stats=encode_robot_latents(vae,cfg,samples,device,vae_encode_batch)
                encoded=[encode_sample(s,z,validation) for s,z in zip(samples,latents)]
            else:encoded=[encode_sample(s,validation=validation) for s in samples]
            noises=[];velocities=[];times=[];token_times=[]
            for z,anchor,condition,weights in encoded:
                timestep=schedule.timesteps[len(schedule.timesteps)//2].reshape(1).to(z) if validation else None
                noisy,velocity,t,_=flow_batch(schedule,z,anchor,timestep=timestep)
                noises.append(noisy);velocities.append(velocity);times.append(t)
                token_times.append(token_timesteps(noisy,t,model.base.config.patch_size,known_frames=7))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                # Validation skips DDP bookkeeping but uses exactly the same input contract.
                pred,align,stats=(model if validation else network)(torch.cat(noises),torch.cat(token_times),text,torch.cat([e[2] for e in encoded]),samples)
                per_example=[]
                for i,t in enumerate(times):
                    end=int(samples[i].get('valid_target_latent_count',pred.shape[2]))
                    if end<=7:raise ValueError('No real robot future remains for video supervision')
                    error=weighted_flow_error(pred[i:i+1,:,:end],velocities[i][:,:,:end],encoded[i][3][:,:,:end],known_frames=7)
                    per_example.append((schedule.training_weight(t).to(pred)*error).mean())
                flow=torch.stack(per_example).mean()
                loss=flow+cfg['interaction_loss_weight']*align
            return loss,dict(stats,**vae_stats,video_flow=float(flow.detach()),interaction_loss=float(align.detach()),loss=float(loss.detach()),diffusion_t=sum(t.item() for t in times)/len(times),
                rh20t_fraction=sum(s['dataset']=='RH20T' for s in samples)/len(samples),actual_forward_batch=len(samples))
        checkpoint_writer=AsyncFullCheckpointWriter(run,rank,world,Path(code_snapshot).stem)
        def save_checkpoint():
            if prefetcher is not None:prefetcher.pause()
            save_began=time.monotonic()
            checkpoint_writer.drain()  # Bound memory to one snapshot, normally already finished.
            status('snapshotting_complete_checkpoint')
            shard=dict(rank=rank,world_size=world,step=step,new_updates=updates,
                       rng=frozen_cpu_copy(rng_state()),sharded_optimizer=bool(cfg.get('shard_c_optimizer')))
            if shard['sharded_optimizer']:shard.update(zero_optimizer_snapshot(optimizers['c'],rank))
            payload=None
            if rank==0:
                payload=dict(schema=cfg['schema'],config=frozen_cpu_copy(cfg),step=step,new_updates=updates,
                    control=frozen_cpu_copy({n:p for n,p in control.state_dict().items() if not n.startswith('base.')}),
                    q=legacy_q['q'] if cached512 else frozen_cpu_copy(q.state_dict()),
                    q_trainable_names=frozen_cpu_copy(legacy_q['q_trainable_names'] if cached512 else model.q_trainable_names),
                    q_optimizer=legacy_q['q_optimizer'] if cached512 else frozen_cpu_copy(optimizers['q'].state_dict()),
                    lora=frozen_cpu_copy({n:p for n,p in model.base.named_parameters() if '.lora_' in n}),
                    lora_optimizer=frozen_cpu_copy(optimizers['lora'].state_dict()),
                    sampler_counter=sampler_offset+updates*cfg['effective_batch'],data_version=frozen_cpu_copy(data.summary),
                    source_checkpoint_sha256=cfg['source_checkpoint_sha256'],active_training_pool=frozen_cpu_copy(pool.state),
                    rank_workload=workload_contract(cfg))
                if not shard['sharded_optimizer']:payload['optimizer']=frozen_cpu_copy(optimizers['c'].state_dict())
                if 'projection' in optimizers:
                    payload['projection_optimizer']=frozen_cpu_copy(optimizers['projection'].state_dict())
                if cached512:
                    payload.update(cached512_reference_projection=frozen_cpu_copy(model.reference_projection.state_dict()),
                                   alignment_supervision_policy=frozen_cpu_copy(rh20t.alignment_policy_contract),
                                   legacy_q_state_preserved_but_not_loaded=True,
                                   trainable_modules=['C','Wan_LoRA']+(['relation_projection'] if 'projection' in groups else []))
                payload['input_pipeline_runtime']=frozen_cpu_copy(input_runtime)
                if writer:writer.flush()
            durations=[None]*world
            dist.all_gather_object(durations,dict(rank=rank,snapshot_seconds=time.monotonic()-save_began))
            timings=dict(blocking_snapshot_seconds=max(v['snapshot_seconds'] for v in durations),rank_snapshots=durations)
            fields=dict(code_snapshot=code_snapshot,cached512_input=cached512,rank_microbatch_sizes=list(sizes),
                        contains=['legacy_Q_frozen' if cached512 else 'Q','C','Wan_LoRA','all_optimizers','all_rank_RNG','sampler','LR_config','data_version'])
            checkpoint_writer.submit(shard,payload,fields,timings)
            status('training',checkpoint_background=True,checkpoint_snapshot_seconds=timings['blocking_snapshot_seconds'])
        @torch.no_grad()
        def validate():
            if prefetcher is not None:prefetcher.pause()
            status('validating')
            saved=rng_state();model.eval();rows=[]
            try:
                sets=[data,rh20t]
                for dataset in sets:
                    validation_rows=dataset.records['validation']
                    if cached512:
                        from qc_ready_training_pool import select_ready_validation
                        domain='RH20T' if dataset is rh20t else 'H2R'
                        validation_rows,selection=select_ready_validation(cfg,domain,validation_rows)
                        assert validation_rows, 'No verified validation cache for '+domain
                        if rank==0:
                            selection.update(step=step,selected_episodes=[r.get('episode_id',r.get('pair_id'))
                                for r in validation_rows[:cfg['validation_episodes']]])
                            atomic_json(run/('validation_input_selection_'+domain+'.json'),selection)
                    for i,row in enumerate(validation_rows[:cfg['validation_episodes']]):
                        if i%world!=rank:continue
                        torch.manual_seed(cfg['seed']+100000+i)
                        try:
                            if cached512 and dataset is rh20t:
                                from qc_ready_training_pool import CacheInventory
                                ready,reason=CacheInventory(cfg).rh20t(row)
                                if ready is None:raise ValueError(reason)
                                row.update({k:ready[k] for k in ('feature_folder','labels','labels_sha256','eligible_origins')})
                            elif not cached512:inputs.ensure('RH20T' if dataset is rh20t else 'H2R',row)
                            sample=dataset.load(row,0,device)
                        except ValueError as error:
                            if cfg.get('round20261105_full_cohort'):raise
                            with (run/f'validation_unavailable_rank{rank}.jsonl').open('a') as f:
                                f.write(json.dumps(dict(step=step,episode=row.get('episode_id',row.get('pair_id')),error=str(error)))+'\n')
                            continue
                        inputs.release();loss,stats=loss_on(sample,True)
                        assert torch.isfinite(loss)
                        rows.append(stats)
                gathered=[None]*world;dist.all_gather_object(gathered,rows)
                if rank==0:
                    values=sum(gathered,[]);assert values,'No valid held-out validation inputs'
                    averages={k:sum(v[k] for v in values)/len(values) for k in values[0]}
                    if cached512:
                        averages['rh20t_supervision_fraction']=averages['rh20t_supervised_examples']/averages['rh20t_examples'] if averages['rh20t_examples'] else 0.
                    for k,v in averages.items():writer.add_scalar('validation/'+k,v,step)
                    for domain in (0.,1.):
                        subset=[v for v in values if v['rh20t_fraction']==domain]
                        if subset:
                            for k in ('video_flow','token_alignment','loss'):
                                writer.add_scalar(('validation_RH20T/' if domain else 'validation_H2R/')+k,sum(v[k] for v in subset)/len(subset),step)
                    atomic_json(run/f'validation_step{step:06d}.json',dict(step=step,episodes=len(values),**averages));writer.flush()
            finally:restore_rng(saved);model.train()
        if fast_inputs:
            def prepare_cpu_microbatch(key,sampler_rng):
                update,micro=key
                return [sample_row(update,micro,item,torch.device('cpu'),sampler_rng,True) for item in range(local_batch)]
            prefetcher=OrderedCPUInputPrefetch(prepare_cpu_microbatch)
        if rank==0:
            atomic_json(run/'input_pipeline_contract.json',dict(version='cpu_lookahead_exact_windows_v1',enabled=fast_inputs,
                vae_encode_batch=vae_encode_batch,private_prefetch_rng=True,unconsumed_samples_excluded_from_checkpoint=True,
                unchanged_config=True,global_batch=24,physical_gpu_ids=cfg.get('physical_gpu_ids'),
                original_latent_cache_key_preserved=True,loss_and_splits_preserved=True))
        preflight_rows=[]
        torch.cuda.reset_peak_memory_stats()
        for next_update in range(updates+1,cfg['additional_steps']+1):
            checkpoint_writer.check()
            began=time.monotonic();status('training')
            if prefetcher is not None and next_update%int(pool.policy.get('refresh_every_updates',100))==0:prefetcher.pause()
            if not preflight and pool.refresh(next_update,rank,dist):
                if prefetcher is not None:prefetcher.discard()
                orders.clear();data.summary['active_training_pool']=pool.state
                if rank==0:
                    atomic_json(run/'active_training_pool.json',dict(step=step,sampler_counter=sampler_offset+updates*cfg['effective_batch'],**pool.state))
                    atomic_json(run/'data_version.json',data.summary)
            factor=learning_rate_factor(cfg,next_update)
            for k,opt in optimizers.items():
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group['lr']=cfg[k+'_learning_rate']*factor
            probe_params=parameter_probes(groups,control,cfg)
            sums={};probes={k:[p.detach().clone() for p in values] for k,values in probe_params.items()} if next_update==initial_updates+1 else None
            stage_seconds=dict(data_seconds=0.,forward_seconds=0.,backward_seconds=0.)
            for micro in range(cfg['gradient_accumulation']):
                context=network.no_sync() if micro<cfg['gradient_accumulation']-1 else contextlib.nullcontext()
                with context:
                    stage_began=time.monotonic()
                    if prefetcher is None:sample=[sample_row(next_update,micro,item) for item in range(local_batch)]
                    else:
                        cpu_sample,prepared_seconds=prefetcher.take((next_update,micro))
                        following=(next_update,micro+1) if micro+1<cfg['gradient_accumulation'] else (next_update+1,0)
                        if following[0]<=cfg['additional_steps']:prefetcher.submit(following)
                        with (run/f'sampled_episodes_rank{rank}.jsonl').open('a') as f:
                            for s in cpu_sample:f.write(json.dumps(s.pop('_sampling_record'))+'\n')
                        sample=[move_cached_sample(s,device) for s in cpu_sample]
                        del cpu_sample
                    stage_seconds['data_seconds']+=time.monotonic()-stage_began;stage_began=time.monotonic()
                    inputs.release();loss,stats=loss_on(sample)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite total loss')
                    stage_seconds['forward_seconds']+=time.monotonic()-stage_began;stage_began=time.monotonic()
                    (loss*backward_scale(cfg,rank)).backward()
                    torch.cuda.synchronize()
                    stage_seconds['backward_seconds']+=time.monotonic()-stage_began
                for k,v in local_metric_sums(stats,cfg,rank).items():sums[k]=sums.get(k,0)+v
                del sample,loss
            stage_began=time.monotonic()
            norms={}
            for k,parameters in groups.items():
                norm=torch.nn.utils.clip_grad_norm_(parameters,cfg['max_grad_norm'])
                norms['grad_'+k]=validate_gradient_norm(k,norm);optimizers[k].step()
            torch.cuda.synchronize()
            stage_seconds['optimizer_seconds']=time.monotonic()-stage_began
            updates=next_update;step=cfg['source_step']+updates
            sums.update(norms,seconds=time.monotonic()-began,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,
                        accepted_alignment_pairs=sums['aligned_pairs']*cfg['effective_batch'],
                        **{'lr_'+k:cfg[k+'_learning_rate']*factor for k in optimizers})
            if pool.enabled:
                sums.update(ready_H2R_episodes=pool.state['counts']['H2R'],ready_RH20T_episodes=pool.state['counts']['RH20T'],
                            ready_pool_total=pool.state['total'],blocking_GPU_preprocessing=0.)
            if probes:
                changes={k:max(float((p.detach()-old).abs().max()) for p,old in zip(values,probes[k])) for k,values in probe_params.items()}
                assert all(np.isfinite(v) and (v>0 or k=='projection') for k,v in changes.items()),changes
                if not cached512:assert model_hash(q.backbone)==frozen_hash
                atomic_json(run/f'first_update_rank{rank}.json',dict(step=step,module_max_delta=changes,**norms,
                    dino_unchanged=True,wan_base_original_weights_frozen=all(not p.requires_grad for n,p in model.base.named_parameters() if '.lora_' not in n),
                    aligned_pairs=sums['aligned_pairs'],accepted_alignment_pairs_local=sums['accepted_alignment_pairs']/world,
                    projection_zero_initial_gradient_allowed='projection' in groups,
                    train_inference_inputs_identical=True,cached512_input=cached512,visual_Q_loaded=not cached512))
            timing=dict(step=step,rank=rank,actual_forward_batch=local_batch,seconds=sums['seconds'],
                        peak_memory_gib=sums['peak_memory_gib'],allocated_gib=torch.cuda.memory_allocated()/2**30,
                        reserved_gib=torch.cuda.memory_reserved()/2**30,**stage_seconds)
            if preflight:timing['metrics']={k:sums[k] for k in ('loss','video_flow','interaction_loss','aligned_pairs','diffusion_t')}
            with (run/f'workload_timing_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(timing)+'\n')
            extrema=torch.tensor([sums['seconds'],sums['peak_memory_gib']],device=device)
            dist.all_reduce(extrema,op=dist.ReduceOp.MAX)
            keys=sorted(sums);totals=torch.tensor([sums[k] for k in keys],device=device);dist.all_reduce(totals);totals/=world
            if rank==0:
                means=dict(zip(keys,totals.tolist()))
                means.update(step_wall_max_seconds=float(extrema[0]),peak_memory_max_gib=float(extrema[1]))
                if cached512:
                    means['rh20t_supervision_fraction']=means['rh20t_supervised_examples']/means['rh20t_examples'] if means['rh20t_examples'] else 0.
                if writer:
                    for k,v in means.items():writer.add_scalar('train/'+k,v,step)
                    writer.flush()
                with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,new_updates=updates,**means))+'\n')
                status('training',**means)
                if not preflight and cfg.get('round20261105_full_cohort') and updates==1:
                    atomic_json(run/'FORMAL_TRAINING_STARTED.json',dict(
                        formal_training_started=True, actual_optimizer_updates=updates,
                        step=step, pid=os.getpid(), world_size=world, effective_batch=cfg['effective_batch'],
                        code_snapshot=code_snapshot, config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
                        full_cohort_readiness_sha256=digest_file(run/'full_cohort_readiness.json'),
                        updated_unix=time.time()))
            if preflight:
                preflight_rows.append(timing)
                if args.workload_preflight_save_at==updates:
                    save_checkpoint();checkpoint_writer.drain();dist.barrier()
                if updates-initial_updates>=args.workload_preflight_steps:
                    torch.save({k:[p.detach().cpu().clone() for p in values] for k,values in probe_params.items()},run/f'parameter_probes_rank{rank}.pt')
                    collected=[None]*world;dist.all_gather_object(collected,preflight_rows)
                    if rank==0:
                        atomic_json(run/'PREFLIGHT_RESULT.json',dict(passed=True,source_step=restored_step,
                            source_checkpoint_sha256=loaded_sha256,actual_model_forward_backward_optimizer=True,
                            rank_workload=workload_contract(cfg),rank_timings=collected,
                            temporary_updates_discarded=updates-initial_updates,
                            production_checkpoint_unchanged=True,production_sampler_and_rng_not_advanced=True))
                    status('preflight_complete_discarded');break
                continue
            limit_reached=args.limit_new_updates is not None and updates-initial_updates>=args.limit_new_updates
            stopflag=torch.tensor(int(stop or limit_reached or (run/'SAVE_AND_STOP').exists()),device=device);dist.all_reduce(stopflag,op=dist.ReduceOp.MAX)
            final=updates==cfg['additional_steps']
            if updates==2 or (resume and updates==initial_updates+1) or updates%cfg['checkpoint_interval']==0 or stopflag.item() or final:save_checkpoint()
            if updates==2 or (resume and updates==initial_updates+1) or updates%cfg['validation_interval']==0 or final:validate()
            if stopflag.item():
                status('waiting_for_final_checkpoint');checkpoint_writer.drain();dist.barrier()
                status('stopped_at_saved_step');break
        else:
            status('waiting_for_final_checkpoint');checkpoint_writer.drain();dist.barrier();status('complete')
        if prefetcher is not None:prefetcher.close()
        checkpoint_writer.close()
        if writer:writer.close()
    except Exception as error:
        status('failed',error_type=type(error).__name__,error=str(error))
        import traceback
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush()
        # A failed rank must exit promptly so torchrun can terminate siblings
        # blocked in NCCL. destroy_process_group can itself deadlock here.
        os._exit(1)
    dist.destroy_process_group()

if __name__=='__main__':main()
