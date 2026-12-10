# AASIST 가중치를 브라우저용 float32 바이너리 + JSON 목차로 내보냄 (BN은 추론용 scale/shift로 접음)
import json,sys,torch,numpy as np
sys.path.insert(0,'aasist'); from models.AASIST import Model
name=sys.argv[1]
cfg=json.load(open(f'aasist/config/{name}.conf'))['model_config']
m=Model(cfg); m.load_state_dict(torch.load(f'aasist/models/weights/{name}.pth',map_location='cpu')); m.eval()
T={}
def bn(mod):
    s=(mod.weight/torch.sqrt(mod.running_var+mod.eps)).detach(); return s, (mod.bias-mod.running_mean*s).detach()
T['sinc']=m.conv_time.band_pass
s,b=bn(m.first_bn); T['fbn']=torch.cat([s,b])
for i,blk in enumerate(m.encoder):
    r=blk[0]
    T[f'e{i}.c1.w']=r.conv1.weight; T[f'e{i}.c1.b']=r.conv1.bias
    s,b=bn(r.bn2); T[f'e{i}.bn2.s']=s; T[f'e{i}.bn2.b']=b
    T[f'e{i}.c2.w']=r.conv2.weight; T[f'e{i}.c2.b']=r.conv2.bias
    if r.downsample: T[f'e{i}.ds.w']=r.conv_downsample.weight; T[f'e{i}.ds.b']=r.conv_downsample.bias
for k,v in m.state_dict().items():
    if k.startswith(('encoder','conv_time','first_bn')) or 'num_batches' in k: continue
    T[k]=v
for k in list(T): 
    if k.endswith('.bn.weight'):
        p=k[:-len('.weight')]; mod=dict(m.named_modules())[p]; s,b=bn(mod); T[p+'.s']=s; T[p+'.b']=b
        for q in ['weight','bias','running_mean','running_var']: T.pop(p+'.'+q,None)
idx={}; off=0; blobs=[]
for k,v in T.items():
    a=v.detach().float().numpy().astype('<f4').ravel(); idx[k]=[off,list(v.shape)]; off+=a.size; blobs.append(a)
np.concatenate(blobs).tofile(f'{name}.bin')
json.dump({'cfg':cfg,'idx':idx},open(f'{name}.json','w'))
print(name, off*4, 'bytes', len(idx),'tensors')
