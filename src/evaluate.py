from itertools import product
import json,traceback,random,shutil,datetime
from pathlib import Path
from utils import *
from check_cuda import verify
from fusion import fuse_pair
from metrics import coco,pr,diagnose,bootstrap
from predict import Detector,infer,benchmark

def combine(cfg,rows,raw,p,group=None):
    return {r['id']:fuse_pair(raw['RGB'][r['id']],raw['IR'][r['id']],r['width'],r['height'],cfg.classes,p,group) for r in rows}

def choose_v2(grid,base):
    passed=[x for x in grid if all(v>u for v,u in zip(x['halves'],base))]
    return max(passed,key=lambda a:a['mean']) if passed else None

def select(cfg,rows,raw):
    gt=read(cfg.data/'val.json')
    grid=cfg.c['fusion']
    v1=[]
    for ir,iou in product(grid['ir'],grid['iou']):
        p=dict(ir=ir,iou=iou)
        m=coco(gt,rows,combine(cfg,rows,raw,p),cfg.names,quick=True)
        v1.append(dict(params=p,**m))
        print('V1 val',v1[-1])
    best=max(v1,key=lambda a:a['map'])['params']
    raw['V1']=combine(cfg,rows,raw,best)
    shuffled=rows.copy()
    random.Random(cfg.c['seed']).shuffle(shuffled)
    parts=[shuffled[::2],shuffled[1::2]]
    def halves(pred):
        return [coco(gt,sub,pred,cfg.names,quick=True)['map'] for sub in parts]
    base=halves(raw['V1'])
    cache={(g,w):combine(cfg,rows,raw,dict(A=w,B=w,iou=best['iou']),g) for g in ['A','B'] for w in grid['ir']}
    def join(a,b):
        return {i:sorted(r+cache['B',b][i],key=lambda x:-x[-1]) for i,r in cache['A',a].items()}
    v2=[]
    for a,b in product(grid['ir'],repeat=2):
        scores=halves(join(a,b))
        v2.append(dict(params=dict(A=a,B=b,iou=best['iou']),halves=scores,mean=sum(scores)/2,passes=all(x>y for x,y in zip(scores,base))))
        print('V2 val',v2[-1])
    chosen=choose_v2(v2,base)
    p=chosen['params'] if chosen else dict(A=best['ir'],B=best['ir'],iou=best['iou'])
    raw['V2']=join(p['A'],p['B']) if chosen else raw['V1']
    return dict(algorithm='NumPy class-aware WBF (avg)',V1=v1,V2=v2,baseline_halves=base,negative=not bool(chosen),
        half_ids=[[x['id'] for x in part] for part in parts],params=dict(V1=best,V2=p))

def fuse(cfg):
    if cfg.freeze.exists():
        cfg.frozen()
        print("已冻结，复用 val")
        return
    require(not cfg.lock.exists(),"已访问 test，禁止重新选参")
    t=cfg.trained()
    verify(cfg.device)
    rows=cfg.rows('val')
    nets={b:Detector(cfg,b,t) for b in BRANCH}
    raw=infer(cfg,rows,nets)
    selection=select(cfg,rows,raw)
    speed=benchmark(cfg,rows,nets,selection['params'],t,negative=selection['negative'])
    result={}
    gt=read(cfg.data/'val.json')
    for m in MODELS:
        ap,_=coco(gt,rows,raw[m],cfg.names)
        result[m]={**ap,**pr(rows,raw[m],cfg.names),**speed[m]}
    val=cfg.results/'metrics_val.json'
    write(val,dict(models=result,selection=selection,n=len(rows),environment=env(cfg.device)))
    write(cfg.freeze,dict(time=now(),training=t,params=selection['params'],negative=selection['negative'],predict=cfg.c['predict'],
        thresholds={k:v['threshold'] for k,v in result.items()},fusion=cfg.c['fusion'],bootstrap=cfg.c['bootstrap'],val_sha=sha(val),
        data_sha={k:sha(cfg.data/k) for k in ('val.json','test.json','pairs.json','train_pairs.json','val_pairs.json','test_pairs.json','audit.json')}))
    print("已冻结",sha(cfg.freeze))

def log(cfg,line):
    with cfg.testlog.open('a',encoding='utf8') as f: f.write(f'- {now()} {line}\n')

def evaluate(cfg):
    f=cfg.frozen()
    reason=cfg.a.repair_reason.strip()
    if cfg.lock.exists() and not reason:
        cfg.complete()
        print('test 已评测，读取旧结果')
        return
    verify(cfg.device)
    paths=['metrics_test.json','test_predictions.json','bootstrap.json']
    if cfg.lock.exists():
        require(reason and len(reason)>=6,"需具体程序错误说明")
        backup=cfg.results/'repairs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup.mkdir(parents=True)
        for p in [cfg.lock,cfg.analysis,cfg.choice,cfg.freeze,cfg.testlog]+[cfg.results/k for k in paths]:
            if p.exists(): shutil.copy2(p,backup/p.name)
        if cfg.analysis.exists(): cfg.analysis.unlink()
        log(cfg,'程序修复重跑 '+reason+' 旧结果 '+str(backup))
    manifest=dict(status='running',started=now(),freeze_sha=sha(cfg.freeze),repair_reason=reason,environment=env(cfg.device),
        code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},split_sha=cfg.split_hash())
    write(cfg.lock,manifest)
    log(cfg,'开始四模型统一 test，冻结 '+manifest['freeze_sha'])
    try:
        rows=cfg.rows('test')
        gt=read(cfg.data/'test.json')
        raw=infer(cfg,rows,{b:Detector(cfg,b,f['training']) for b in BRANCH})
        raw['V1']=combine(cfg,rows,raw,f['params']['V1'])
        raw['V2']=raw['V1'] if f['negative'] else combine(cfg,rows,raw,f['params']['V2'])
        val=read(cfg.results/'metrics_val.json')['models']
        boot={}
        result={}
        for m in MODELS:
            ap,events=coco(gt,rows,raw[m],cfg.names,keep=m in ('V1','V2'))
            if events is not None: boot[m]=events
            th=f['thresholds'][m]
            measurements={k:val[m][k] for k in ('params','gflops','fps')}
            cm,fail=diagnose(rows,raw[m],th)
            result[m]=dict(**ap,**pr(rows,raw[m],cfg.names,th),**measurements,confusion=cm,failures=fail)
        ci=bootstrap(boot['V1'],boot['V1'] if f['negative'] else boot['V2'],result['V1']['map'],result['V2']['map'],len(rows),f['bootstrap'],cfg.c['seed'])
        write(cfg.results/paths[2],ci)
        write(cfg.results/paths[1],json.dumps(raw,separators=(',',':'),allow_nan=False))
        write(cfg.results/paths[0],dict(n=len(rows),models=result,bootstrap={k:v for k,v in ci.items() if k!='samples'}))
        manifest.update(status='complete',finished=now(),artifacts={k:sha(cfg.results/k) for k in paths})
        write(cfg.lock,manifest)
        log(cfg,'完成，指标 SHA256 '+manifest['artifacts'][paths[0]])
    except BaseException as exc:
        write(cfg.lock,{**manifest,'status':'failed','error':str(exc)})
        log(cfg,'中止 '+str(exc))
        raise
if __name__=='__main__': evaluate(Config())
