import ast, hashlib, json, os, runpy, sys, inspect
if not __debug__:
    raise RuntimeError('Optimized Python turns off verification. Unset PYTHONOPTIMIZE.')
from pathlib import Path
from collections import defaultdict
from PIL import Image
import torch
from safetensors import safe_open

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    return json.loads(Path(p).read_text())
def log(*a):
    print('AUDIT', *a, flush=True)
def dump():
    (folder/'audit.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')

folder = Path(os.environ['OUTPUT_DIR']).parent
ck = Path(os.environ['LVLM_CKPT'])
dmroot = Path(os.environ['ZIMAGE_DIR'])
q = Path(os.environ['QWEN_VL_DIR'])
source = Path(os.environ['AP'])/'train_denoiser_clean_qwen3vl_evaluation_with_relection_v3_60.py'
config = Path(os.environ['CONFIG'])
data = Path(os.environ['EVAL_DATA'])
assert sha(source)=='e9c1aac5cc1295f380569b96777f57bd43a7c08716b789b33b4165b81f110bd0'
assert sha(config)=='bd863c3c5dfcafa765eaf0cbf12580ba711090f431646ec27cafd8c30b9eff51'
preparation=load(folder/'prepare.json')
assert sha(data)==preparation['resolved_sha256'], 'Prepared JSON changed after preflight'
assert sha(ck/'denoise_projector.bin')==preparation['projector_sha256']
assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='backward' for n in ast.walk(ast.parse(source.read_text())))
sample, = load(data)
for key, digest in preparation['image_sha256'].items():
    assert sha(sample[key])==digest, f'Image changed after preparation: {key}'
assert ck.name=='checkpoint-122000' and dmroot.name=='z_image_merged_lora_3'
idx = load(ck/'univa/model.safetensors.index.json')['weight_map']
ar_idx = {k:v for k,v in idx.items() if k.startswith(('model.','visual.','lm_head.'))}
assert len(ar_idx)==729 and ar_idx==load(q/'model.safetensors.index.json')['weight_map']
for fname in set(ar_idx.values()):
    assert (q/fname).samefile(ck/'univa'/fname)
dm_idx = load(dmroot/'transformer/diffusion_pytorch_model.safetensors.index.json')['weight_map']
assert len(dm_idx)==521
info=dict(sample=sample['id'],input_sha256=sha(sample['f_path_white'] or sample['f_path_trans']),entry_sha256=sha(source),
          data_sha256=sha(data),ar='checkpoint-122000/univa',projector='checkpoint-122000/denoise_projector.bin',
          dm=dmroot.name,dm_adapter=None,dm_steps=0,projector_shapes=[],ar_calls=0,device=os.environ['GPU_INDEX'])
log('sample',info['sample'],'AR index verified',len(ar_idx),'DM index',len(dm_idx))
dump()
sys.argv=[str(source),str(config)]
entry=runpy.run_path(str(source), run_name='codia_evaluation')
main=entry['main']
g=main.__globals__
OC=entry['OmegaConf']
conf=OC.merge(OC.structured(entry['UnivaTrainingDenoiseConfig']), OC.load(str(config)))
m=conf.model_config
m.zimage_lora_path=None
assert m.zimage_lora_path is None and not m.train_flux_lora
assert m.exchange_pretrained_qwen_model and m.dual_te_fusion
OC.save(conf, folder/'effective.yaml', resolve=True)
assert Path(m.pretrained_lvlm_name_or_path)==ck/'univa'
assert Path(m.pretrained_qwen_model_path)==q
assert Path(m.pretrained_mlp2_path)==ck/'denoise_projector.bin'
assert Path(m.pretrained_denoiser_name_or_path)==dmroot and Path(m.denoiser_config.zimage_path)==dmroot
assert conf.training_config.num_validation_images==1
info.update(seed_ar=conf.training_config.seed,seed_dm=42,dual_te=m.dual_te_fusion,
            cfg_text=m.zimage_cfg_text_scale,cfg_image=m.zimage_cfg_image_scale)
log('CoDiA full inference, no DM LoRA. CFG:',info['cfg_text'],info['cfg_image'])
dump()

def verify(folder,index,state,tag,dtype=None):
    missing=index.keys()-state.keys()
    assert not missing,(tag,'missing',list(missing)[:6])
    groups=defaultdict(list)
    for k,fname in index.items():groups[fname].append(k)
    matched=0
    for fname,names in sorted(groups.items()):
        checks=[]
        with safe_open(str(folder/fname),framework='pt',device='cpu') as f:
            for key in names:
                live=state[key]
                saved=f.get_tensor(key).to(live.device,dtype=dtype or live.dtype)
                assert saved.shape==live.shape,(key,saved.shape,live.shape)
                checks.append((saved.to(live.dtype)==live).all().item())
                del saved
        mismatch=[key for key,ok in zip(names,checks) if not ok]
        assert not mismatch,(tag,'different tensors',len(mismatch),mismatch[:4])
        matched+=len(names)
        log(tag,'verified',matched,'/',len(index))
    return matched

original_validation=g['log_validation']
def validation(*args,**kwargs):
    values=inspect.signature(original_validation).bind(*args,**kwargs).arguments
    model=values['unwrapped_lvlm_model']
    tower=model.denoise_tower
    dm=values['pipe'].transformer
    assert dm is tower.denoiser
    ar=model.state_dict()
    projector=torch.load(m.pretrained_mlp2_path,map_location='cpu',weights_only=True)
    assert len(projector)==4
    for k,t in projector.items():
        assert k.startswith('denoise_tower.denoise_projector.') and torch.equal(ar[k],t.to(ar[k])),k
    info['projector_matched']=len(projector)
    log('Projector exact',len(projector))
    info['ar_matched']=verify(ck/'univa',ar_idx,ar,'AR')
    dump()
    current=dm.state_dict()
    assert current.keys()==dm_idx.keys() and not any('lora_' in k.lower() for k in current)
    info['dm_matched']=verify(dmroot/'transformer',dm_idx,current,'DM',torch.bfloat16)
    dump()
    def proj_hook(module,inputs,output):
        info['projector_shapes'].append(list(output.shape))
        log('projector forward',list(output.shape))
    def dm_hook(module,inputs,kwargs):
        cap=kwargs['cap_feats'][0][0]
        info['dm_steps']+=1
        if info['dm_steps']==1:
            info['dm_condition_shape']=list(cap.shape)
            info['condition_finite']=bool(torch.isfinite(cap).all())
            info['condition_sha256']=hashlib.sha256(cap.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            info['noise_sha256']=hashlib.sha256(kwargs['x'][0][-1].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        if info['dm_steps'] in (1,15,30):
            log('DM forward',info['dm_steps'],info['dm_condition_shape'])
            dump()
    ph=tower.denoise_projector.register_forward_hook(proj_hook)
    dh=dm.register_forward_pre_hook(dm_hook,with_kwargs=True)
    old_gen=model.generate
    def count_generate(*a,**kw):
        info['ar_calls']+=1
        log('AR generate',info['ar_calls'])
        return old_gen(*a,**kw)
    model.generate=count_generate
    try:
        result=original_validation(*args,**kwargs)
        info['final_prompt']=result[0]
    finally:
        ph.remove()
        dh.remove()
        model.generate=old_gen
        dump()
    return result

review=g['reflection_and_correction_loop']
def record_review(*args,**kwargs):
    info['ar_initial']=kwargs.get('initial_output')
    dump()
    answer,history=review(*args,**kwargs)
    info['review_rounds']=len(history)
    info['ar_final']=answer
    dump()
    return answer,history
g['reflection_and_correction_loop']=record_review
g['log_validation']=validation
main(conf,attn_implementation='sdpa')
out=Path(os.environ['OUTPUT_DIR'])/'predicted_images/0000.png'
with Image.open(out) as im:
    im.load()
    info['size']=list(im.size)
    assert im.size==(800,800) and im.mode=='RGB'
    assert any(lo != hi for lo, hi in im.getextrema()), 'Constant image, possible decoder fallback'
info['image_sha256']=sha(out)
info['peak_mib']=round(torch.cuda.max_memory_allocated()/1048576,1)
assert info['final_prompt']==load(out.parents[1]/'titles_comparison.json')[0]['pred_title']
assert 'ar_final' in info and info['final_prompt']==info['ar_final'], 'Review stage did not finish'
assert info['ar_calls']>0 and info['projector_shapes'] and info['dm_steps']==30 and info['condition_finite']
info['complete']=True
dump()
log('COMPLETE',info['image_sha256'])
