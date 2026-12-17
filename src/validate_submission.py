"""逐 split 严格校验。CLI 还会检查本地逐图处理记录和包摘要。"""
import json,math,zipfile,io,codecs
from collections import Counter
from pathlib import PurePosixPath
from utils import Config,digest,sha,read,write,safe_member,require,now

def provenance(cfg):
    from pathlib import Path
    base=Path(__file__).resolve().parent
    code={n:sha(base/n) for n in ('predict.py','infer_flir.py','utils.py','validate_submission.py')}
    source=sha(cfg.paths['flir'])
    return dict(source_sha256=source,code_sha=code,
                signature=digest([sha(cfg.freeze),source,cfg.c['splits'],cfg.ids,code]))

def inventory(cfg,z):
    infos={}
    names=set(z.namelist())
    for split,n in cfg.c['splits'].items():
        found=[x for x in z.namelist() if (x==split+'/image_info.json' or x.endswith('/'+split+'/image_info.json')) and '__MACOSX' not in x]
        require(len(found)==1,'找不到唯一元数据 '+split)
        p=found[0]
        data=json.loads(z.read(p).decode('utf-8-sig'))
        rows=data['images']
        require(len(rows)==n,split+' 图片数量错误')
        db={}
        paths=set()
        for x in rows:
            i,w,h=x['id'],x['width'],x['height']
            require(type(i) is int and i not in db and type(w) is int and type(h) is int and min(w,h)>0,split+' 元数据非法')
            f=str(PurePosixPath(p).parent/safe_member(x['file_name']))
            require(f in names and f not in paths,f)
            db[i]=(w,h,f)
            paths.add(f)
        infos[split]=db
    return infos

def entries(stream):
    # incremental parser for large result files, strict first token and UTF-8
    first=stream.read(1)
    while first and first in b' \n\t\r': first=stream.read(1)
    require(first==b'[','必须是无 BOM 的 JSON 数组')
    stream.seek(0)
    try: import ijson
    except ImportError:
        obj=json.loads(stream.read().decode('utf8'))
        require(type(obj) is list,'top-level list')
        yield from obj
    else: yield from ijson.items(stream,'item',use_float=True)

def check(rows,db,allowed):
    seen=Counter()
    previous=1.
    ids=set()
    for j,r in enumerate(rows):
        require(type(r) is dict and set(r)=={'image_id','category_id','score','bbox'},f'字段错误 #{j}')
        i,k,s,b=r['image_id'],r['category_id'],r['score'],r['bbox']
        require(type(i) is int and i in db and type(k) is int and k in allowed,f"ID 错误 #{j}")
        require(type(s) is float and .001<=s<=previous and math.isfinite(s),f"score 非法或未降序 #{j}")
        previous=s
        require(type(b) is list and len(b)==4 and all(type(v) is float and math.isfinite(v) for v in b),f"bbox 类型 #{j}")
        x,y,w,h=b
        W,H,_=db[i]
        require(min(x,y)>=0 and min(w,h)>0 and x+w<=W+1e-7 and y+h<=H+1e-7,f"越界或退化框 #{j}")
        seen[i,k]+=1
        require(seen[i,k]<=100,f"每图每类超限 {i,k}")
        ids.add(i)
    return dict(boxes=sum(seen.values()),empty_images=len(db)-len(ids),images=len(db))

def validate(path,infos,allowed):
    stats={}
    with zipfile.ZipFile(path) as z:
        names=[k+'.json' for k in infos]+['README.txt']
        require(len(infos)==4 and sorted(z.namelist())==sorted(names),'ZIP 根目录或文件数量错误')
        r=z.read('README.txt').decode('utf8')
        require(r.strip() and not r.startswith('\ufeff'),'README 非法')
        for split,db in infos.items():
            with z.open(split+'.json') as f: stats[split]=check(entries(f),db,allowed)
    return stats

def run(cfg):
    f=cfg.frozen()
    status=read(cfg.results/'flir_run.json')
    require(all(status.get(k)==v for k,v in provenance(cfg).items()),'FLIR 源、推理代码或缓存签名不一致')
    require(status['freeze_sha']==sha(cfg.freeze) and status['sha256']==sha(cfg.zip),'提交包来源校验失败')
    with zipfile.ZipFile(cfg.paths['flir']) as z: infos=inventory(cfg,z)
    for k,db in infos.items():
        require(sorted(status['processed'][k])==sorted(db),k+' 存在漏图或重复图')
    stats=validate(cfg.zip,infos,set(cfg.ids))
    require(stats==status['stats'],'提交统计不一致')
    write(cfg.results/'submission_validation.json',dict(status='pass',time=now(),sha256=status['sha256'],stats=stats))
    print('提交校验通过',stats)
if __name__=='__main__': run(Config())
