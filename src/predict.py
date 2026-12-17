import time, statistics, math
import numpy as np
from PIL import Image
from utils import BRANCH,MODELS,require,clip,read
from fusion import fuse_pair

def decode(source,thermal=False):
    with Image.open(source) as im:
        if thermal: im=im.convert('L')
        return np.ascontiguousarray(np.asarray(im.convert('RGB'))[:,:,::-1])

class Detector:
    def __init__(self,cfg,b,t):
        from ultralytics import YOLO
        self.net=YOLO(str(cfg.weight(b)))
        require(list(self.net.names.values())==cfg.names,'权重类别顺序不符')
        self.opts=dict(**cfg.c['predict'],device=cfg.device,imgsz=t['options']['imgsz'],verbose=False,save=False,batch=1)
    def __call__(self,im):
        result=self.net.predict(source=im,**self.opts)[0]
        h,w=im.shape[:2]
        require(tuple(result.orig_shape)==(h,w),'原图尺寸不一致')
        require(self.net.predictor.device.type=='cuda','推理未使用 CUDA')
        rows=[]
        # Ultralytics Results.boxes.xyxy 已撤销 letterbox，不能再次缩放
        for x,y,r,b,s,k in result.boxes.data.detach().cpu().float().tolist():
            require(all(map(math.isfinite,(x,y,r,b,s,k))) and 0<=s<=1 and 0<=k<6,'invalid detector output')
            x,y,r,b=clip((x,y,r,b),w,h)
            if r>x and b>y and s>=self.opts['conf']: rows.append([int(k),x,y,r,b,s])
        return sorted(rows,key=lambda r:-r[-1])

def infer(cfg,rows,nets):
    out={b:{} for b in BRANCH}
    for i,x in enumerate(rows):
        for b in BRANCH:
            im=decode(cfg.img(b,x))
            require(im.shape[:2]==(x['height'],x['width']),x['stem'])
            out[b][x['id']]=nets[b](im)
        if i%100==0: print('推理',i,len(rows))
    return out

def benchmark(cfg,rows,nets,params,t,negative=False):
    names=MODELS[:-1] if negative else MODELS
    out=_measure(cfg,rows,nets,params,t,names)
    if negative:
        out['V2']={**out['V1'],'reused_from':'V1'}
    return out

def _measure(cfg,rows,nets,params,t,names):
    import torch
    from thop import profile
    from ultralytics import YOLO
    rng=np.random.default_rng(cfg.c['seed'])
    sample=[rows[i] for i in rng.choice(len(rows),60,replace=len(rows)<60)]
    batches=[{b:decode(cfg.img(b,r)) for b in BRANCH} for r in sample]
    out={}
    for name in names:
        times=[]
        for j,imgs in enumerate(batches):
            torch.cuda.synchronize()
            st=time.perf_counter()
            if name in BRANCH: nets[name](imgs[name])
            else:
                h,w=imgs['IR'].shape[:2]
                fuse_pair(nets['RGB'](imgs['RGB']),nets['IR'](imgs['IR']),w,h,cfg.classes,params[name])
            torch.cuda.synchronize()
            if j>=10: times.append(time.perf_counter()-st)
        out[name]=dict(fps=1/statistics.median(times),ms=[1000*v for v in times])
        if name in BRANCH:
            net=YOLO(str(cfg.weight(name))).model.float().eval().to(f'cuda:{cfg.device}')
            sz=t['options']['imgsz']
            with torch.inference_mode():
                macs,_=profile(net,inputs=(torch.zeros((1,3,sz,sz),device=next(net.parameters()).device),),verbose=False)
            out[name].update(params=sum(p.numel() for p in net.parameters()),gflops=macs*2/1e9)
            del net
        else:
            for key in ('params','gflops'): out[name][key]=sum(out[b][key] for b in BRANCH)
    return out
