"""进程隔离保证 OOM 后释放 CUDA。作废方案保留在独立目录。"""
import csv, gc, inspect, os, statistics, subprocess, sys, time, math
from pathlib import Path
from utils import Config, BRANCH, env, read,write,sha,require,now,digest,shutil,yaml,archive_dir,training_records
from check_cuda import verify

def initial(cfg,model):
    p=cfg.paths['pretrained']/(model+'.pt')
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        old=os.getcwd()
        try:
            os.chdir(p.parent)
            attempt_download_asset(p.name)
        finally: os.chdir(old)
    require(p.exists(),f'请预置 COCO 权重 {p}')
    return p

def autobatch(cfg,model,size):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.autobatch import check_train_batch_size
    m=YOLO(str(initial(cfg,model))).model.to(cfg.device if isinstance(cfg.device,str) else f'cuda:{cfg.device}').train()
    for name,param in m.named_parameters():
        if param.is_floating_point() and '.dfl.' not in name: param.requires_grad_(True)
    kw=dict(model=m,imgsz=size,amp=cfg.c['train']['amp'],batch=-1,max_num_obj=4*max(len(x['boxes']) for x in cfg.rows('train')))
    try:
        result=int(check_train_batch_size(**{k:v for k,v in kw.items() if k in inspect.signature(check_train_batch_size).parameters}))
    except torch.cuda.OutOfMemoryError:
        result=2
    finally:
        del m
        gc.collect()
        torch.cuda.empty_cache()
    return result

def returned_files(path):
    return {n:sha(path/n) for n in ('job.json','results.csv','epochs.json','weights/best.pt','weights/last.pt')}

def recovery(path,last_exists,resumable):
    marker=path/'train_returned.json'
    if marker.exists():
        require(read(marker)==returned_files(path),'训练返回标记与产物不一致')
        return 'finish'
    if last_exists:
        require(resumable,'last.pt 无法续训且没有完成证据，保留现场，请核验日志')
        return 'resume'
    require(not any((path/n).exists() for n in ('epochs.json','results.csv','weights/best.pt')),
            '已有训练记录但缺少 last.pt，拒绝覆盖')
    return 'new'

def worker(cfg,path):
    import torch
    from ultralytics import YOLO
    job=read(path/'job.json')
    verify(cfg.device)
    opts=job['opts']
    print("训练",job)
    last=path/'weights/last.pt'
    resume=False
    if last.exists():
        # 只读取本机刚生成的可信 checkpoint
        ck=torch.load(last,map_location='cpu',weights_only=False)
        resume=ck.get('epoch',-1)>=0 and ck.get('optimizer') is not None
        del ck
    if recovery(path,last.exists(),resume)=='finish':
        print("训练已正常返回，复核完成记录")
    else:
        model=YOLO(str(last if resume else job['init']))
        log=path/'epochs.json'
        events=read(log) if log.exists() and resume else {}
        start=[0.]
        def check(t):
            if int(t.batch_size)!=opts['batch']: raise RuntimeError('SYNC_OOM batch changed')
            if not t.device.type=='cuda': raise RuntimeError("GPU 不可用")
            if t.args.imgsz!=opts['imgsz'] or t.args.epochs!=opts['epochs']:
                raise RuntimeError("断点或实际训练参数不一致")
        def begin(t):
            check(t)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start[0]=time.perf_counter()
        def finish(t):
            check(t)
            torch.cuda.synchronize()
            if not start[0] or t.epoch < 0: return
            events[str(t.epoch+1)]=dict(seconds=time.perf_counter()-start[0],peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                optimizer=type(t.optimizer).__name__,lr=[float(g['lr']) for g in t.optimizer.param_groups],amp=bool(t.amp),
                initial_lr=[float(g.get('initial_lr',g['lr'])) for g in t.optimizer.param_groups])
            write(log,events)
            start[0]=0.
        model.add_callback("on_train_epoch_start",begin)
        model.add_callback("on_fit_epoch_end",finish)
        if resume: model.train(resume=True,device=cfg.device)
        else: model.train(**opts)
        write(path/'train_returned.json',returned_files(path))
    ev,rows,key=training_records(path,opts['epochs'])
    best=max(rows,key=lambda r:float(r[key]))
    info=dict(completed=now(),epochs_run=len(rows),best_val_map_epoch=int(float(best['epoch'])),median_s=statistics.median(v['seconds'] for v in ev.values()),
        last_s=ev[str(max(map(int,ev)))]['seconds'],peak_GiB=max(v['peak_GiB'] for v in ev.values()),
        first=ev[str(min(map(int,ev)))],sha256=sha(path/'weights/best.pt'),run=str(path.relative_to(cfg.out)))
    write(path/'done.json',info)

def one(cfg,plan,kind,b):
    # 只变更正式轮数时复用相同的 2 epoch 冒烟，不再重复训练。
    effective=dict(plan['options'])
    if kind=='smoke': effective['epochs']=2
    folder=cfg.runs/(kind+'_'+digest(effective)[:12])/b
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'done.json').exists():
        done=read(folder/'done.json')
        training_records(folder,effective['epochs'],done)
        if (folder/'train_returned.json').exists():
            recovery(folder,True,False)
        require(sha(folder/'weights/best.pt')==done['sha256'],'best.pt 已改变')
        return done
    o=plan['options']
    init=initial(cfg,o['model'])
    require(sha(init)==o['init_sha'],'预训练权重已改变')
    opt={**cfg.c['train'],**{k:o[k] for k in ('epochs','imgsz','workers','batch')}}
    opt.update(project=str(folder.parent),name=b,exist_ok=True,seed=cfg.c['seed'],save=True,plots=False,
        data=str(cfg.data/b/('smoke.yaml' if kind=='smoke' else 'data.yaml')),cache=False)
    if kind=='smoke': opt.update(epochs=2,close_mosaic=0)
    job=dict(opts=opt,init=str(init))
    if (folder/'job.json').exists(): require(read(folder/'job.json')==job,'断点参数不一致')
    write(folder/'job.json',job)
    write(folder/'effective.yaml',yaml.safe_dump(cfg.c,allow_unicode=True))
    with open(folder/'train.log','a') as log:
        proc=subprocess.Popen([sys.executable,'-u',__file__,'--config',str(folder/'effective.yaml')],env={**os.environ,'M3FD_JOB':str(folder)},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        tail=''
        for s in proc.stdout:
            print(s,end='')
            log.write(s)
            log.flush()
            tail=(tail+s)[-32000:]
        code=proc.wait()
    if code:
        t=tail.lower()
        if any(k in t for k in ('out of memory','sync_oom','cublas_status_alloc_failed','cuda error: memory')): return 'oom'
        if any(k in t for k in ('dataloader worker','bus error','shared memory','brokenpipeerror','too many open files')): return 'workers'
        raise RuntimeError(f"训练进程退出 {code}，检查 {folder}/train.log。修复后重跑相同命令")
    return read(folder/'done.json')

def change(cfg,p,why):
    o=p['options']
    before=dict(o)
    if why=='workers':
        require(o['workers']>0,'workers=0 仍失败，请查日志')
        o['workers']=2 if o['workers']>2 else 0
    elif why=='oom' and o['batch']>2: o['batch']//=2
    elif why=='time' and o['epochs']>50: o['epochs']=50
    elif o['model']=='yolov8s':
        o['model']='yolov8n'
        o['init_sha']=sha(initial(cfg,o['model']))
    elif o['imgsz']>320:
        o['imgsz']=max(320,o['imgsz']-128)
    else: raise RuntimeError(f"已达共同下限 {o} 仍出现 {why}，检查日志和预算")
    p['history'].append(dict(time=now(),reason=why,before=before,after=dict(o),estimate_h=p.get('estimate_h')))
    print("同步调整",p['history'][-1])
    write(cfg.plan,p)

def run(cfg,smoke=False):
    require((cfg.data/'ready.json').exists(),'先 prepare')
    if cfg.weights_info.exists():
        cfg.trained()
        print('两分支已完成，复用')
        return
    require(not cfg.freeze.exists() and not cfg.lock.exists(),'已冻结')
    verify(cfg.device)
    import torch
    if cfg.plan.exists():
        p=read(cfg.plan)
        require((p['signature'],p['split'])==(cfg.signature,cfg.split_hash()),"计划已锁定")
    else:
        opt=cfg.c['train']
        raw=autobatch(cfg,'yolov8s',opt['imgsz'])
        batch=8 if raw>=8 else 4 if raw>=4 else 2
        p=dict(signature=cfg.signature,split=cfg.split_hash(),environment=env(cfg.device),autobatch=raw,history=[],
            options=dict(model='yolov8s',batch=batch,imgsz=opt['imgsz'],epochs=opt['epochs'],workers=opt['workers'],init_sha=sha(initial(cfg,'yolov8s'))))
        write(cfg.plan,p)
        gc.collect()
        torch.cuda.empty_cache()
    while True:
        def pair(kind):
            data={}
            for b in BRANCH:
                v=one(cfg,p,kind,b)
                if isinstance(v,str):
                    change(cfg,p,v)
                    return None
                data[b]=v
            return data
        s=pair('smoke')
        if s is None: continue
        n=cfg.c['sizes'][0]
        # 用第二轮，排除启动和首轮缓存。同比例估算含验证的成对总耗时。
        p['estimate_h']=sum(v['last_s'] for v in s.values())*n/min(n,cfg.c['smoke_size'])*p['options']['epochs']/3600
        write(cfg.plan,p)
        print('预计双分支正式训练小时数',p['estimate_h'])
        if p['estimate_h']>cfg.c['budget_hours']:
            change(cfg,p,'time')
            continue
        if smoke: return
        both=pair('train')
        if both is None: continue
        for b,v in both.items():
            target=cfg.weights/b
            target.mkdir(exist_ok=True)
            for name in ('best.pt','last.pt','results.csv','epochs.json','train.log','args.yaml'):
                src=cfg.out/v['run']/('weights' if name.endswith('.pt') else '')/name
                shutil.copy2(src,target/name)
            v['sources']={name:sha(target/name) for name in ('results.csv','epochs.json','args.yaml')}
        require(both['RGB']['first']['amp']==both['IR']['first']['amp'],'两支 AMP 模式不一致')
        require(both['RGB']['first']['optimizer']==both['IR']['first']['optimizer'],'两支优化器不一致')
        write(cfg.weights_info,{**p,**both,'requested':cfg.c['train']})
        return
if __name__=='__main__':
    if os.environ.get('M3FD_JOB'): worker(Config(),Path(os.environ['M3FD_JOB']))
    else: run(Config())
