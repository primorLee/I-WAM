"""Read-only, autoregressive H2R rollouts for the cached-token C+LoRA branch."""
import argparse, fcntl, gc, hashlib, importlib.util, json, math, os
from pathlib import Path
import shutil, subprocess, sys, time, traceback
import cv2, numpy as np, torch
from copied_c_checkpoint_codec import digest_file
from qc_cached512_data import unique_frame_positions, validate_human_frame_mapping, read_video
from qc_cached512_modules import CachedTokenOnly, forecast_cached_latents
from wan5b_native_weights import load_base, make_native_vae
from wan5b_long_demo_microbatch import Wan5BMicrobatchRelationRGBControl


def atomic(path, value):
    path=Path(path);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def pixel_hash(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def tokens_for_window(packet,row,cfg,seconds,device):
    """Select only human tokens with the exact training temporal encoding."""
    if row.get('dataset')=='RH20T':
        from qc_rollout_rh20t_inputs import tokens_for_window as rh_tokens
        return rh_tokens(packet,row,cfg,seconds,device)
    fps=row['estimated_source_fps'];start=round(seconds*fps)
    source=np.asarray(packet['source_indices']);valid=np.where((source>=start)&(source<=start+6*fps))[0]
    if len(valid)<2 and not cfg.get('confirmed_input_policy'):raise ValueError(f'Insufficient real human tokens: {row["episode_id"]} at {seconds}s')
    take=valid[np.unique(np.rint(np.linspace(0,len(valid)-1,min(cfg['human_token_frames'],len(valid)))).astype(int))]
    frames=unique_frame_positions([int(source[i]) for i in take],lambda i:24+round((i-start)/fps*24),169)
    window=[max(0,start+round((i-24)*fps/24)) for i in range(24)]+[min(row['frames']-1,start+round(i*fps/24)) for i in range(145)]
    metadata=[];values=[];human=packet['human']
    for frame in frames:
        position=24+round((frame-start)/fps*24);window[position]=frame
        index=int(np.where(source==frame)[0][0]);a,b=map(int,human['offsets'][index:index+2])
        for j in range(a,b):
            metadata.append((frame,int(human['subjects'][j]),int(human['objects'][j]),position));values.append(human['features'][j].float())
    if metadata or not cfg.get('confirmed_input_policy'):validate_human_frame_mapping(metadata,window)
    value=torch.stack(values).to(device) if values else torch.empty(0,512,device=device)
    assert value.ndim==2 and value.shape[1]==512 and torch.isfinite(value).all()
    return value,metadata,window,dict(source_frames=frames,real_demo_seconds=[start/fps,min(row['source_span_seconds'],start/fps+6)],
                                      partial_terminal_demo=seconds+6>row['source_span_seconds'],tokens=len(values),feature_tensor_sha256=pixel_hash(value.cpu().numpy()))


def load_human_packet(row,cfg):
    if row.get('dataset')=='RH20T':
        from qc_rollout_rh20t_inputs import load_packet
        return load_packet(row,cfg)
    path=Path(cfg['teacher_feature_cache'])/row['cache_name'];receipt=json.loads(path.with_suffix('.json').read_text())
    assert digest_file(path)==receipt['sha256']
    packet=torch.load(path,map_location='cpu',weights_only=False)
    assert packet['episode_id']==row['episode_id'] and packet['split']==row['split']
    assert row['split'] in ('train','validation')
    assert packet['source_sha256']==row['source_sha256']
    packet.pop('robot',None)  # Robot future features have no inference role.
    return packet,receipt['sha256']


def write_video(path,frames,fps=24):
    path=Path(path);temp=path.with_name(path.stem+'.partial.mp4')
    h,w=frames.shape[1:3]
    ffmpeg=shutil.which('ffmpeg')
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[ffmpeg,'-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}',
         '-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','16',
         '-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for frame in frames:proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close();error=proc.stderr.read().decode();assert proc.wait()==0,error
    except BaseException:
        proc.kill();proc.wait();raise
    # The prepared environment bundles ffmpeg, but not the ffprobe executable.
    # Decode the complete encoded stream to verify its real frame count.
    capture=cv2.VideoCapture(str(temp));actual_fps=capture.get(cv2.CAP_PROP_FPS);count=0
    try:
        while True:
            ok,frame=capture.read()
            if not ok:break
            assert frame.shape==(h,w,3);count+=1
    finally:capture.release()
    assert count==len(frames) and abs(actual_fps-fps)<1e-6
    probe=dict(decoded_frames=count,width=w,height=h,fps=actual_fps,duration=count/actual_fps,complete_stream_decoded=True)
    temp.replace(path)
    return dict(path=path.name,frames=len(frames),seconds=len(frames)/fps,sha256=digest_file(path),probe=probe)


def claim(plan,out,gpu):
    with (out/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        queue=json.loads((out/'queue.json').read_text())
        for scene in plan['scenes']:
            name=scene['name']
            if name not in queue:
                queue[name]=dict(pid=os.getpid(),physical_gpu=gpu,claimed_unix=time.time())
                atomic(out/'queue.json',queue);return scene
    return None


def prepare(args):
    cfg=json.loads(Path(args.config).read_text());root=Path(cfg['project_root']);out=Path(args.output)
    assert cfg['cached_interaction_tokens'] and not cfg['full_demo_rgb_enabled'] and not cfg['future_completion_video_enabled']
    assert cfg['robot_history_seconds']==1 and cfg['target_seconds']==4
    out.mkdir(parents=True,exist_ok=True);assert not (out/'plan.json').exists()
    cp=Path(args.checkpoint);cp_receipt=json.loads(cp.with_suffix('.json').read_text())
    assert cp_receipt['complete'] and cp_receipt['step']==3008 and cp.stat().st_size==cp_receipt['bytes']
    assert digest_file(cp)==cp_receipt['sha256']=='607870237f649d3cf6687e821588a9e76a5e64fa0b33d897ddef69bc2dadb2f2'
    manifest_sha=digest_file(cfg['dataset'])
    manifest=json.loads(Path(cfg['dataset']).read_text());rows=[r for r in manifest['records'] if r['split']==args.split]
    reference=json.loads(Path(args.reference_plan).read_text()) if args.reference_plan else None
    if reference:
        assert reference['checkpoint']['sha256']==cp_receipt['sha256'] and reference['config']==cfg
        assert reference['manifest_sha256']==manifest_sha
        assert reference['denoise_steps']==args.denoise_steps and reference['seed']==1729
    training_pool=None;pool_records={}
    if args.split=='train':
        payload=torch.load(cp,map_location='cpu',weights_only=False,mmap=True)
        assert payload['step']==3008 and payload['config']==cfg
        training_pool=payload['active_training_pool']
        sampler_counter=payload['sampler_counter']
        del payload;gc.collect()
        assert digest_file(training_pool['path'])==training_pool['sha256']
        pool=json.loads(Path(training_pool['path']).read_text())
        assert pool['all_rows_are_train'] and pool['holdouts_preserved']
        assert pool['source_manifests']['H2R']==manifest_sha
        pool_records={r['episode']:r for r in pool['records'] if r['dataset']=='H2R'}
        rows=[r for r in rows if r['episode_id'] in pool_records]
    choices=[('cup','grab cup','grab_cup'),('cube','grab cube','grab_cube'),('plate','place into plate','grab_to_plate2'),
             ('box','push box','push_box'),('pull_plate','pull plate','pull_plate')]
    scenes=[]
    for name,title,task in choices:
        candidates=[r for r in rows if r['task']==task and 16<=r['source_span_seconds']<=24 and
                    (Path(cfg['teacher_feature_cache'])/r['cache_name']).exists() and all(Path(r[s+'_rgb']['path']).is_file() for s in ('human','robot'))]
        assert candidates,task
        target=next((s['seconds'] for s in reference['scenes'] if s['name']==name),20) if reference else 20
        row=min(candidates,key=lambda r:(abs(r['source_span_seconds']-target),r['episode_id']))
        for side in ('human','robot'):assert digest_file(row[side+'_rgb']['path'])==row[side+'_rgb']['sha256']
        packet,cache_sha=load_human_packet(row,cfg)
        if args.split=='train':
            assert pool_records[row['episode_id']]['split']=='train'
            assert pool_records[row['episode_id']]['teacher_feature_sha256']==cache_sha
        duration=row['source_span_seconds'] if args.seconds is None else min(args.seconds,row['source_span_seconds'])
        rounds=math.ceil((duration-1)/4)
        inputs=[tokens_for_window(packet,row,cfg,1+4*i,torch.device('cpu'))[3] for i in range(rounds)]
        scenes.append(dict(name=name,title=title,row=row,seconds=duration,rounds=rounds,cache_sha256=cache_sha,token_windows=inputs,
                           checkpoint_training_pool_member=args.split=='train',matching_validation_seconds=target if reference else None))
        del packet
    plan=dict(schema='cached512_full_rollout_v1',created_unix=time.time(),config=cfg,checkpoint=cp_receipt,
              checkpoint_read_only=True,seed=1729,denoise_steps=args.denoise_steps,denoise_strength=1.,scheduler_shift=5.,fps=24,
              physical_gpus=[4,5,6,7],training_gpus_untouched=[0,1,2,3],initial_observation_seconds=1.,initial_observation_frames=25,
              continuation='previous_generated_last_25_RGB_frames',future_robot_reference_is_display_only=True,
              human_RGB_direct=False,mask_completion_video=False,conditioning='immutable 512-D human interaction tokens + robot history',
              duration_policy='demonstration_full_duration' if args.seconds is None else 'requested_seconds_capped_at_real_source',
              manifest_sha256=manifest_sha,scenes=scenes,split=args.split,
              checkpoint_training_pool=training_pool,
              checkpoint_sampler_counter=sampler_counter if args.split=='train' else None,
              comparison_reference_plan=str(args.reference_plan) if reference else None,
              selection_policy='nearest reference duration then episode ID; no ranking by generated quality')
    atomic(out/'queue.json',{});atomic(out/'plan.json',plan)
    print(json.dumps({'prepared':True,'output':str(out),'checkpoint':3008,'scenes':[{k:s[k] for k in ('name','title','seconds','rounds')} for s in scenes]},ensure_ascii=False),flush=True)


def worker(args):
    gpu=int(os.environ['CUDA_VISIBLE_DEVICES']);assert gpu in (4,5,6,7)
    out=Path(args.output);plan=json.loads((out/'plan.json').read_text());cfg=plan['config'];root=Path(cfg['project_root']);os.chdir(root)
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.cuda.set_device(0);device=torch.device('cuda',0)
    report_path=out/f'worker_gpu{gpu}.json'
    def report(phase,**kw):atomic(report_path,dict(phase=phase,pid=os.getpid(),physical_gpu=gpu,time=time.time(),**kw))
    try:
        report('loading_checkpoint_and_models')
        cp=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=False,mmap=True)
        assert cp['step']==3008 and cp['config']==cfg and cp['config']['cached_interaction_tokens']
        assert cp['lora'] and cp['control'] and not cp['config']['full_demo_rgb_enabled']
        control_cfg=json.loads(Path(cfg['control_config']).read_text())
        control=Wan5BMicrobatchRelationRGBControl(load_base(cfg),**control_cfg['control'])
        missing,extra=control.load_state_dict(cp['control'],strict=False)
        assert not extra and all(k.startswith('base.') for k in missing)
        model=CachedTokenOnly(control,cfg['lora_rank'],cfg['lora_alpha'],teacher_anchor_weight=0).to(device).eval().requires_grad_(False)
        params=dict(model.base.named_parameters());assert set(cp['lora'])=={n for n in params if '.lora_' in n}
        with torch.no_grad():
            for name,value in cp['lora'].items():params[name].copy_(value)
        control.checkpointing=False;del cp;gc.collect();torch.cuda.empty_cache()
        text=torch.load(root/'cache/qc_token_text.pt',map_location=device,weights_only=True)
        vae=make_native_vae(cfg)
        spec=importlib.util.spec_from_file_location('rollout_flow',os.environ.get('IWAM_FLOW_MATCH',str(root/'third_party/diffsynth_flow_match.py')))
        flow=importlib.util.module_from_spec(spec);spec.loader.exec_module(flow)
        @torch.inference_mode()
        def encode(history):
            pixels=torch.from_numpy(history).permute(3,0,1,2).to(device).float()/127.5-1
            with torch.autocast('cuda',dtype=torch.bfloat16):z=torch.stack(vae.encode([pixels]))
            assert z.shape==(1,48,7,cfg['height']//16,cfg['width']//16)
            return z
        while True:
            scene=claim(plan,out,gpu)
            if scene is None:break
            dest=out/scene['name'];dest.mkdir(exist_ok=True);row=scene['row'];start_time=time.monotonic()
            def status(phase,**kw):
                value=dict(phase=phase,scene=scene['name'],pid=os.getpid(),gpu=gpu,time=time.time(),**kw)
                atomic(dest/'status.json',value);report(phase,scene=scene['name'],**kw);print(json.dumps(value),flush=True)
            packet,cache_sha=load_human_packet(row,cfg);assert cache_sha==scene['cache_sha256']
            robot_row=scene.get('robot_start_row',row)
            fps=robot_row['estimated_source_fps'];start=round(fps)
            initial_indices=[max(0,start+round((i-24)*fps/24)) for i in range(25)]
            if row.get('dataset')=='RH20T':
                from qc_rollout_rh20t_inputs import initial_history
                history=initial_history(row,cfg)
            else:history=read_video(robot_row['robot_rgb']['path'],initial_indices,cfg['width'],cfg['height'])
            initial=history.copy();streams=[initial];records=[];previous_hash=None
            write_video(dest/'robot_history_initial.mp4',history)
            for r in range(scene['rounds']):
                seconds=1+4*r;seed=plan['seed']+r
                status('encoding_history',round=r+1,rounds=scene['rounds'])
                assert r==0 or pixel_hash(history)==previous_hash
                np.save(dest/f'round_{r+1:02d}_actual_history.npy',history,allow_pickle=False)
                write_video(dest/f'round_{r+1:02d}_history.mp4',history)
                with torch.inference_mode():
                    anchor=encode(history);h,metadata,window,audit=tokens_for_window(packet,row,cfg,seconds,device)
                    schedule=flow.FlowMatchScheduler('Wan');schedule.set_timesteps(plan['denoise_steps'],shift=plan['scheduler_shift'])
                    class ObservedSchedule:
                        timesteps=schedule.timesteps
                        def __init__(self):self.count=0
                        def step(self,*values):
                            result=schedule.step(*values);self.count+=1
                            if self.count==1 or self.count%5==0:status('denoising',round=r+1,rounds=scene['rounds'],iteration=self.count,denoise_steps=plan['denoise_steps'])
                            return result
                    z=forecast_cached_latents(model,ObservedSchedule(),anchor,text,h,metadata,window,seed=seed)
                    assert torch.equal(z[:,:,:7],anchor)
                    with torch.autocast('cuda',dtype=torch.bfloat16):decoded=vae.decode([z[0].float()])[0]
                    pixels=((decoded.clamp(-1,1).permute(1,2,3,0)+1)*127.5).round().byte().cpu().numpy()
                assert pixels.shape==(121,cfg['height'],cfg['width'],3)
                pixels[:25]=history;future=pixels[25:].copy();assert len(future)==96
                record=dict(round=r+1,nominal_prediction_seconds=[seconds,seconds+4],display_retained_until=min(scene['seconds'],seconds+4),
                            seed=seed,denoise_steps=plan['denoise_steps'],human_token_input=audit,
                            history_source='actual '+row.get('dataset','H2R')+' first second' if r==0 else 'previous generated last second',
                            history_sha256=pixel_hash(history),future_sha256=pixel_hash(future),
                            segment=write_video(dest/f'round_{r+1:02d}_future4s.mp4',future))
                history=pixels[-25:].copy();previous_hash=pixel_hash(history);record['next_history_sha256']=previous_hash
                streams.append(future);records.append(record);atomic(dest/'rounds.json',records)
                status('round_complete',round=r+1,rounds=scene['rounds']);del z,decoded,pixels,h,anchor
            full_frames=round(scene['seconds']*24);rollout=np.concatenate(streams)[:full_frames]
            assert len(rollout)==full_frames and np.array_equal(rollout[:25],initial)
            # References are decoded after generation and cannot enter any model call.
            if row.get('dataset')=='RH20T':
                from qc_rollout_rh20t_inputs import references
                human,truth,full_demo=references(row,cfg,full_frames)
            else:
                indices=np.clip(np.rint(np.arange(full_frames)*row['estimated_source_fps']/24).astype(int),0,row['frames']-1)
                human=read_video(row['human_rgb']['path'],indices,cfg['width'],cfg['height']);full_demo=human
                robot_indices=np.clip(np.rint(np.arange(full_frames)*fps/24).astype(int),0,robot_row['frames']-1)
                truth=read_video(robot_row['robot_rgb']['path'],robot_indices,cfg['width'],cfg['height'])
            status('exporting_complete_videos',rounds=scene['rounds'])
            assets=[write_video(dest/'rollout_full.mp4',rollout),write_video(dest/'generated_future_full.mp4',rollout[25:]),
                    write_video(dest/'human_demonstration.mp4',full_demo),write_video(dest/'robot_reference.mp4',truth)]
            canvases=[]
            for i,(a,b,c) in enumerate(zip(human,rollout,truth)):
                panels=[cv2.resize(v,(416,240),interpolation=cv2.INTER_AREA) for v in (a,b,c)]
                canvas=np.full((278,1248,3),245,np.uint8);canvas[38:]=np.concatenate(panels,axis=1)
                labels=['Human demo (offline aligned)' if row.get('dataset')=='RH20T' else 'Human demonstration',
                        'WM rollout' if i>=25 else 'Observed robot (first 1s)','Real robot reference']
                for j,label in enumerate(labels):cv2.putText(canvas,label,(j*416+10,25),cv2.FONT_HERSHEY_SIMPLEX,.58,(35,40,46),1,cv2.LINE_AA)
                canvases.append(canvas)
            assets.append(write_video(dest/'comparison.mp4',np.stack(canvases)))
            sheet=np.concatenate([rollout[min(full_frames-1,round(t*24))] for t in np.linspace(0,scene['seconds']-1/24,6)],axis=1)
            cv2.imwrite(str(dest/'contact_sheet.jpg'),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
            receipt=dict(scene=scene['name'],title=scene['title'],episode_id=row['episode_id'],split=row['split'],checkpoint_step=3008,
                         dataset=row.get('dataset','H2R'),robot_initial_episode_id=robot_row['episode_id'],
                         robot_initial_split=robot_row['split'],scenario=scene.get('scenario','paired_recording'),
                         green_side=scene.get('green_side'),evaluation_notes=scene.get('evaluation_notes'),
                         checkpoint_training_pool_member=scene.get('checkpoint_training_pool_member',False),
                         checkpoint_training_pool_sha256=(plan.get('checkpoint_training_pool') or {}).get('sha256'),
                         checkpoint_sha256=plan['checkpoint']['sha256'],physical_gpu=gpu,seconds=scene['seconds'],frames=full_frames,
                         fps=24,history_seconds=1,observed_prefix_frames=25,pure_generated_frames=full_frames-25,
                         no_future_robot_pixels_or_tokens=True,no_future_robot_condition=row.get('dataset')!='RH20T',
                         offline_oracle_demonstration_timing=row.get('dataset')=='RH20T',human_RGB_direct=False,mask_completion_video=False,
                         source_timing=row['time_precision'],source_human_sha256=row['human_rgb']['sha256'],source_robot_sha256=robot_row['robot_rgb']['sha256'],
                         human_token_cache_sha256=cache_sha,rounds=records,files=assets,completed_unix=time.time(),elapsed_seconds=time.monotonic()-start_time)
            atomic(dest/'receipt.json',receipt);status('complete',seconds=scene['seconds'],rounds=scene['rounds'])
            del streams,canvases,rollout,human,truth,packet;gc.collect()
        report('complete')
    except BaseException as exc:
        report('failed',error=repr(exc),traceback=traceback.format_exc());raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--output',required=True)
    p.add_argument('--config');p.add_argument('--checkpoint');p.add_argument('--seconds',type=float);p.add_argument('--denoise-steps',type=int,default=50)
    p.add_argument('--split',choices=['train','validation'],default='validation');p.add_argument('--reference-plan')
    args=p.parse_args()
    if args.prepare:prepare(args)
    else:worker(args)


if __name__=='__main__':main()
