"""唯一一次按 stem 构建划分。预览仅从 train 取。"""
import itertools, os, random, zipfile, xml.etree.ElementTree as ET, math, io
from collections import Counter,defaultdict
from pathlib import PurePosixPath
from PIL import Image, ImageDraw, ImageChops
import numpy as np
from utils import Config,BRANCH,require,sha,write,read,digest,safe_member,clip,xywh,yaml,shutil

def stratify(labels,sizes,seed):
    """Iterative stratification on image presence, exact cardinalities, seeded ties."""
    rng=random.Random(seed)
    n=len(labels)
    require(n==sum(sizes),'配对总数错误')
    left=list(sizes)
    target=np.outer(sizes,np.sum(labels,axis=0))/n
    bins=[[] for _ in sizes]
    todo=set(range(n))
    groups=[set(np.flatnonzero(col).tolist()) for col in np.asarray(labels).T]
    def choose(items,key):
        vals=[(key(i),i) for i in items]
        best=max(k for k,i in vals)
        return rng.choice([i for k,i in vals if k==best])
    while todo:
        active=[k for k,g in enumerate(groups) if g]
        k=choose(active,lambda k:-len(groups[k])) if active else None
        pool=sorted(groups[k] if active else todo)
        rng.shuffle(pool)
        for i in pool:
            j=choose([j for j,x in enumerate(left) if x],lambda j:(target[j,k] if active else 0,left[j]))
            bins[j].append(i)
            target[j]-=labels[i]
            left[j]-=1
            for g in groups: g.discard(i)
            todo.remove(i)
    return [sorted(x) for x in bins]

def members(z):
    out={k:{} for k in ('Annotation','Vis','Ir')}
    for m in z.infolist():
        p=PurePosixPath(m.filename)
        key=p.parent.name
        if key not in out or '__MACOSX' in p.parts or p.name.startswith('.'): continue
        if p.suffix.lower()!=('.xml' if key=='Annotation' else '.png'): continue
        safe_member(m.filename)
        require(p.stem not in out[key],f"重复 {m.filename}")
        out[key][p.stem]=m
    require(out['Vis'].keys()==out['Ir'].keys()==out['Annotation'].keys(),"三目录 stem 集合不一致")
    return out

def parse(xml,stem,names,w,h,counts,raw):
    root=ET.fromstring(xml)
    if PurePosixPath(root.findtext('filename','').replace('\\','/')).stem!=stem: counts['filename_mismatch']+=1
    if (root.findtext('size/width'),root.findtext('size/height'))!=(str(w),str(h)): counts['xml_size_mismatch']+=1
    boxes=[]
    for obj in root.findall('object'):
        name=obj.findtext('name','').strip()
        require(name in names,f'{stem}: 未知标签 {name!r}')
        raw[name]+=1
        for k in ('difficult','truncated'):
            counts[k]+=int(float(obj.findtext(k,'0') or 0)!=0)
        box=[float(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
        require(all(map(math.isfinite,box)),stem)
        bounded=clip(box,w,h)
        counts['clipped']+=int(box!=bounded)
        x,y,bw,bh=xywh(bounded)
        counts['le_1px']+=int(min(bw,bh)<=1)
        if min(bw,bh)<=0:
            counts['discarded']+=1
            continue
        boxes.append([names.index(name),*bounded])
    counts['empty']+=int(not boxes)
    return boxes

def verify_export(data):
    """只读核对目录与清单。额外文件也不能被 YOLO 的递归扫描意外读入。"""
    spec=read(data/'split.json')
    require(sha(data/'split.json')==(data/'split.sha256').read_text().split()[0],'split 摘要错误')
    seen=set()
    for split in ('train','val','test'):
        items=spec[split]
        require(items and len(set(items))==len(items) and seen.isdisjoint(items),split+' 有重复或交叉 stem')
        seen.update(items)
        for b in BRANCH:
            for folder,suffix in [('images','.png'),('labels','.txt')]:
                root=data/b/folder/split
                expected={x+suffix for x in items}
                actual={p.name for p in root.iterdir() if p.is_file() and not p.is_symlink()}
                require(actual==expected and not any(p.is_dir() or p.is_symlink() for p in root.iterdir()),
                        f'{root} 与 split 不一致，缺少 {sorted(expected-actual)[:3]}，多出 {sorted(actual-expected)[:3]}')
    return len(seen)

def export(cfg,rows):
    cats=[{'id':i+1,'name':n} for i,n in enumerate(cfg.names)]
    stats={}
    for split in ('train','val','test'):
        images,anns=[],[]
        instances=Counter()
        present=Counter()
        for r in rows:
            if r['split']!=split: continue
            stem,w,h,i=r['stem'],r['width'],r['height'],r['id']
            images.append(dict(id=i,width=w,height=h,file_name=stem+'.png'))
            labels=[]
            for k,*box in r['boxes']:
                x,y,bw,bh=xywh(box)
                labels.append(f'{k} {(x+bw/2)/w:.10f} {(y+bh/2)/h:.10f} {bw/w:.10f} {bh/h:.10f}')
                instances[cfg.names[k]]+=1
                anns.append(dict(id=len(anns)+1,image_id=i,category_id=k+1,bbox=[x,y,bw,bh],area=bw*bh,iscrowd=0))
            present.update(set(cfg.names[b[0]] for b in r['boxes']))
            for b in BRANCH:
                folder=cfg.data/b
                dst=folder/'images'/split/(stem+'.png')
                dst.parent.mkdir(parents=True,exist_ok=True)
                src=folder/'staging'/(stem+'.png')
                src.replace(dst)
                write(folder/'labels'/split/(stem+'.txt'),'\n'.join(labels))
        write(cfg.data/(split+'.json'),dict(info={},licenses=[],images=images,annotations=anns,categories=cats))
        stats[split]=dict(n=len(images),boxes=dict(instances),presence=dict(present))
    for b in BRANCH:
        base=cfg.data/b
        d=dict(path=str(base),train='images/train',val='images/val',names=cfg.names)
        # test 目录不交给训练器
        write(base/'data.yaml',yaml.safe_dump(d))
        for key,num in [('train',cfg.c['smoke_size']),('val',max(1,cfg.c['smoke_size']//4))]:
            files=sorted((base/'images'/key).glob('*.png'))
            subset=random.Random(cfg.c['seed']).sample(files,min(len(files),num))
            write(base/(key+'.txt'),'\n'.join(map(str,subset))+'\n')
            d[key]=key+'.txt'
        write(base/'smoke.yaml',yaml.safe_dump(d))
    return stats

def overlays(cfg,rows):
    pool=[x for x in rows if x['split']=='train']
    for r in random.Random(cfg.c['seed']).sample(pool,min(12,len(pool))):
        for b in BRANCH:
            with Image.open(cfg.img(b,r)) as src: im=src.convert('RGB')
            draw=ImageDraw.Draw(im)
            for k,*box in r['boxes']:
                draw.rectangle(box,outline='yellow',width=2)
                draw.text(box[:2],cfg.names[k],fill='yellow',stroke_width=1,stroke_fill='black')
            p=cfg.figures/'audit'/f"{r['stem']}_{b}.jpg"
            p.parent.mkdir(exist_ok=True)
            im.save(p,quality=94)

def run(cfg):
    data=cfg.data
    source=cfg.paths['m3fd']
    ok=data/'ready.json'
    stamp=dict(zip_sha=sha(source),config=digest([cfg.classes,cfg.c['sizes'],cfg.c['seed'],cfg.c['expected'],cfg.c['smoke_size'],str(data)]))
    if ok.exists():
        require(read(ok)==stamp,"数据/设置/工程位置已更改，请使用独立 paths.output")
        cfg.split_hash()
        print("复用",ok)
        return
    require(not cfg.plan.exists() and not cfg.lock.exists(),'已有训练或评测记录，禁止重新划分')
    counts=Counter(dict.fromkeys(['unreadable','empty','clipped','discarded','truncated','difficult','le_1px','filename_mismatch','ir_not_gray','ir_not_rgb'],0))
    raw=Counter()
    dims=Counter()
    rows=[]
    with zipfile.ZipFile(source) as z:
        m=members(z)
        require(len(m['Vis'])==sum(cfg.c['sizes']),'M3FD 数量不符')
        for idx,stem in enumerate(sorted(m['Vis']),1):
            try:
                for b,key in zip(BRANCH,('Vis','Ir')):
                    buf=z.read(m[key][stem])
                    with Image.open(io.BytesIO(buf)) as im:
                        im.load()
                        if b=='RGB': w,h=im.size
                        else:
                            require(im.size==(w,h),stem+' 红外尺寸不符')
                            counts['ir_not_rgb']+=int(im.mode!='RGB')
                            red,green,blue=im.convert('RGB').split()
                            counts['ir_not_gray']+=int(bool(ImageChops.difference(red,green).getbbox() or ImageChops.difference(red,blue).getbbox()))
                    p=data/b/'staging'/(stem+'.png')
                    p.parent.mkdir(exist_ok=True,parents=True)
                    p.write_bytes(buf)
                boxes=parse(z.read(m['Annotation'][stem]),stem,cfg.names,w,h,counts,raw)
            except Exception as exc:
                counts['unreadable']+=1
                write(data/'audit.json',dict(status='failed',stem=stem,error=str(exc),counts=counts))
                raise
            rows.append(dict(id=idx,stem=stem,width=w,height=h,boxes=boxes))
            dims[f'{w}x{h}']+=1
            if idx%200==0: print('核验配对',idx)
    presence=[[int(any(box[0]==k for box in r['boxes'])) for k in range(6)] for r in rows]
    parts=stratify(presence,cfg.c['sizes'],cfg.c['seed'])
    spec=dict(seed=cfg.c['seed'],algorithm='iterative rarest-label presence, residual deficits, seeded ties')
    for key,indices in zip(('train','val','test'),parts):
        spec[key]=[rows[i]['stem'] for i in indices]
        for i in indices: rows[i]['split']=key
    write(data/'split.json',spec)
    write(data/'split.sha256',sha(data/'split.json')+'  split.json\n')
    write(data/'pairs.json',rows)
    for key in ('train','val','test'):
        write(data/(key+'_pairs.json'),[r for r in rows if r['split']==key])
    stats=export(cfg,rows)
    verify_export(data)
    warnings=[]
    if [raw[n] for n in cfg.names]!=cfg.c['expected']: warnings.append("原始框数与给定统计不符，核对来源")
    if dims.get('1024x768')!=3926: warnings.append("主要分辨率统计与给定值不符")
    if counts['filename_mismatch']!=2284: warnings.append("XML 文件名偏差统计与给定值不符")
    if counts['ir_not_gray'] or counts['ir_not_rgb']: warnings.append("IR 通道偏离预期")
    audit=dict(status='warning' if warnings else 'pass',warnings=warnings,counts=counts,raw=raw,dimensions=dims,split=stats,source=stamp)
    write(data/'audit.json',audit)
    overlays(cfg,rows)
    write(ok,stamp)
    print(audit)
if __name__=='__main__': run(Config())
