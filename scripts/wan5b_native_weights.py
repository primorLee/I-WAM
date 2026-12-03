"""Read original Wan-format 5B weights without modifying the shared model directory."""
import gc,importlib,json,os,sys,types
from pathlib import Path
import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from diffusers import WanTransformer3DModel
from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

def base_model_dir(cfg):
    """Wan2.2-TI2V-5B checkpoint directory; WAN22_CKPT_DIR overrides the config's base_model."""
    return Path(os.environ.get('WAN22_CKPT_DIR',cfg['base_model']))

def native_modules(cfg):
    # Source tree of the official Wan2.2 repository (its `wan` package provides the
    # native VAE and T5 encoder). WAN22_CODE_DIR overrides <project_root>/third_party/Wan2.2.
    path=Path(os.environ.get('WAN22_CODE_DIR',Path(cfg['project_root'])/'third_party/Wan2.2'))/'wan'
    for name,folder in [('wan',path),('wan.modules',path/'modules')]:
        if name not in sys.modules:
            module=types.ModuleType(name);module.__path__=[str(folder)];sys.modules[name]=module
        elif str(folder) not in list(sys.modules[name].__path__):
            raise RuntimeError('Another native Wan checkout is already imported')

def load_base(cfg):
    root=base_model_dir(cfg)
    model_cfg=json.loads(Path(cfg['transformer_config']).read_text())
    with init_empty_weights():
        model=WanTransformer3DModel.from_config(model_cfg)
    keep=model._keep_in_fp32_modules or []
    merged={}
    for shard in sorted(root.glob('diffusion_pytorch_model-*-of-*.safetensors')):
        part=convert_wan_transformer_to_diffusers(load_file(str(shard),device='cpu'))
        overlap=set(part)&set(merged)
        assert not overlap,overlap
        for key,value in part.items():
            dtype=torch.float32 if any(x in key.split('.') for x in keep) else torch.bfloat16
            merged[key]=value.to(dtype=dtype)
        del part;gc.collect()
    assert merged,'No original Wan transformer shards'
    model.load_state_dict(merged,strict=True,assign=True)
    del merged;gc.collect()
    assert not any(p.is_meta for p in model.parameters())
    assert not any(b.is_meta for b in model.buffers())
    assert sum(p.numel() for p in model.parameters())==4999787712
    return model.eval().requires_grad_(False)

def make_native_vae(cfg,device='cuda'):
    native_modules(cfg)
    cls=importlib.import_module('wan.modules.vae2_2').Wan2_2_VAE
    return cls(z_dim=48,c_dim=160,vae_pth=str(base_model_dir(cfg)/'Wan2.2_VAE.pth'),
               dtype=torch.float32,device=device)

@torch.no_grad()
def encode_native_text(cfg,prompts,device='cuda'):
    native_modules(cfg)
    cls=importlib.import_module('wan.modules.t5').T5EncoderModel
    root=base_model_dir(cfg)
    encoder=cls(text_len=512,dtype=torch.bfloat16,device='cpu',
       checkpoint_path=str(root/'models_t5_umt5-xxl-enc-bf16.pth'),
       tokenizer_path=str(root/'google/umt5-xxl'))
    encoder.model.to(device)
    result={}
    for prompt in prompts:
        tokens=encoder([prompt],torch.device(device))[0].cpu()
        padded=torch.zeros((1,512,4096),dtype=tokens.dtype)
        padded[0,:len(tokens)]=tokens
        result[prompt]=padded
    del encoder,tokens;gc.collect();torch.cuda.empty_cache()
    return result
