from pathlib import Path
import argparse, datetime, hashlib, json, os, re, shutil, sys, yaml
from importlib.metadata import version

ROOT=Path(__file__).resolve().parents[1]
MODELS=('RGB','IR','V1','V2')
BRANCH=MODELS[:2]
def require(ok,message):
    if not ok: raise ValueError(message)
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,data):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(data if isinstance(data,str) else json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(p)
def safe_member(s):
    require(s and not s.startswith('/') and '\\' not in s and '..' not in s.split('/'),f"非法路径 {s}")
    return s
def archive_dir(p):
    if p.exists():
        to=p.parent/(p.name+'.old.'+datetime.datetime.now().strftime('%Y%m%d%H%M%S%f'))
        p.rename(to)
        return to
def args(extra=None):
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/default.yaml')
    p.add_argument('--set',action='append',default=[],metavar='key=value')
    p.add_argument('--repair-reason',default='')
    p.add_argument('--final',action='store_true')
    if extra: extra(p)
    return p.parse_args()

class Config:
    def __init__(self,a=None):
        os.chdir(ROOT)
        self.a=a or args()
        self.c=c=yaml.safe_load(Path(self.a.config).read_text())
        for item in self.a.set:
            key,raw=item.split('=',1)
            d=c
            *parts,last=key.split('.')
            for part in parts: d=d[part]
            require(last in d,key)
            d[last]=raw if isinstance(d[last],str) else yaml.safe_load(raw)
        self.paths={k:Path(v).resolve() for k,v in c['paths'].items()}
        self.classes=yaml.safe_load(self.paths['classes'].read_text())
        self.names=[v['name'] for v in self.classes]
        self.ids=[v['flir'] for v in self.classes]
        require(len(set(self.ids))==len(set(self.names))==6 and c['mode']=='DUAL','classes/mode')
        for k in ('name','model'): require(re.fullmatch(r'[\w.-]+',c[k]),k)
        self.out=self.paths['output']
        for n in ('data','logs','results','figures','weights','submissions','runs'):
            path=self.out/n
            setattr(self,n,path)
            path.mkdir(exist_ok=True,parents=True)
        self.docs=self.paths['docs']
        self.docs.mkdir(exist_ok=True,parents=True)
        self.doc=self.docs/f"M3FD_多模态目标检测实验报告_{c['name']}.docx"
        self.zip=self.submissions/f"{c['name']}_{c['model']}_all.zip"
        self.device=c['train']['device']
        self.freeze=self.results/'frozen.json'
        self.lock=self.results/'test_eval_manifest.json'
        self.plan=self.results/'train_plan.json'
        self.testlog=self.results/'TEST_ACCESS_LOG.md'
        self.analysis=self.results/'report_analysis.json'
        self.choice=self.results/'scenes.json'
        self.weights_info=self.results/'training.json'
        self.signature=digest([c[k] for k in ('seed','train','smoke_size','budget_hours')]+[self.classes])
    def weight(self,b):
        return self.weights/b/'best.pt'
    def img(self,b,x):
        return self.data/b/'images'/x['split']/(x['stem']+'.png')
    def rows(self,split):
        rows=read(self.data/(split+'_pairs.json'))
        spec=read(self.data/'split.json')
        require([x['stem'] for x in rows]==spec[split] and all(x['split']==split for x in rows),'配对清单与划分冲突')
        return rows
    def split_hash(self):
        h=sha(self.data/'split.json')
        require(h==(self.data/'split.sha256').read_text().split()[0],"split 已变化")
        return h
    def trained(self):
        t=read(self.weights_info)
        require(t['signature']==self.signature and t['split']==self.split_hash(),"训练配置/划分不一致，请切换输出目录")
        for b in BRANCH:
            require(sha(self.weight(b))==t[b]['sha256'],f"{b} 权重校验失败")
            if t[b].get('sources'):
                training_records(self.weights/b,t['options']['epochs'],t[b])
            for name,expected in t[b].get('sources',{}).items():
                require(sha(self.weights/b/name)==expected,f"{b}/{name} 已改变")
        return t
    def frozen(self):
        f=read(self.freeze)
        require(f['training']==self.trained() and f['predict']==self.c['predict'] and f['fusion']==self.c['fusion'] and f['bootstrap']==self.c['bootstrap'],"冻结后设置改变")
        require(f['val_sha']==sha(self.results/'metrics_val.json'),"val 文件改变")
        val=read(self.results/'metrics_val.json')
        sel=val['selection']
        require(f['params']==sel['params'],'WBF 参数与 val 不一致')
        require(f['negative'] is sel['negative'] and type(f['negative']) is bool,'V2 回退标记与 val 不一致')
        require(f.get('thresholds')=={m:val['models'][m]['threshold'] for m in MODELS},'冻结阈值与 val 不一致')
        for k,v in f['data_sha'].items(): require(sha(self.data/k)==v,k)
        if self.lock.exists(): require(read(self.lock)['freeze_sha']==sha(self.freeze),"test 已锁定，禁止改参")
        return f
    def complete(self):
        f=self.frozen()
        m=read(self.lock)
        require(m['status']=='complete',"请先完成 eval")
        for k,v in m['artifacts'].items(): require(sha(self.results/k)==v,k+' 已变更')
        return f
def env(device):
    import torch,platform
    cpu=next((i.partition(':')[2].strip() for i in Path('/proc/cpuinfo').read_text().splitlines() if i.startswith('model name')),platform.machine())
    return dict(gpu=torch.cuda.get_device_name(device),cuda=torch.version.cuda,cpu=cpu,
        ram_GiB=round(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/2**30,1),
        python=platform.python_version(),versions={k:version(k) for k in ('torch','torchvision','ultralytics','numpy','pycocotools','opencv-python','ultralytics-thop')})
def xywh(box):
    x,y,r,b=map(float,box)
    return [x,y,r-x,b-y]
def xyxy(box):
    x,y,w,h=map(float,box)
    return [x,y,x+w,y+h]
def clip(box,w,h):
    return [min(float(l),max(0.,float(v))) for v,l in zip(box,(w,h,w,h))]
def training_records(folder,limit,done=None):
    """同时支持训练目录、复制到 weights 的 A1 记录及正常早停。"""
    import csv,math
    with open(folder/'results.csv',encoding='utf-8-sig',newline='') as src:
        rows=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(src)]
    ev=read(folder/'epochs.json')
    require(isinstance(ev,dict) and 0<len(rows)<=limit,'训练轮数为空或超出计划')
    require(set(ev)=={str(i) for i in range(1,len(rows)+1)},'epochs.json 与 CSV 轮次不符')
    key=next((k for k in rows[0] if 'mAP50-95' in k),None)
    require(key is not None,'缺 val mAP50-95')
    for i,r in enumerate(rows,1):
        require(float(r['epoch'])==i,'CSV 轮次不连续或重复')
        require(all(math.isfinite(float(v)) for v in r.values()) and 0<=float(r[key])<=1,'训练日志非有限或 AP 越界')
        entry=ev[str(i)]
        for name in ('seconds','peak_GiB'):
            v=entry[name]
            require(math.isfinite(v) and v>=0,'耗时或显存异常')
        require(entry['seconds']>0,'轮次耗时异常')
    if done is not None:
        require(done['epochs_run']==len(rows),'完成记录轮数不匹配')
        best=max(rows,key=lambda r:float(r[key]))
        require(done['best_val_map_epoch']==int(float(best['epoch'])),'最佳验证轮次不一致')
    return ev,rows,key

def strict_sha(path,expected):
    require(sha(path)==expected,'SHA256 不匹配 '+str(path))
