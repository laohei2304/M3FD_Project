import io,json,zipfile,sqlite3,os
from collections import Counter
from utils import *
from check_cuda import verify
from predict import decode,Detector
from validate_submission import inventory,validate,provenance,run as validate_local

def records(i,pred,ids,w,h):
    count=Counter()
    for k,*box,s in sorted(pred,key=lambda r:-r[-1]):
        require(0<=k<len(ids) and 0<=s<=1,'无效预测')
        if s<.001 or count[k]>=100: continue
        x,y,bw,bh=xywh(clip(box,w,h))
        if min(bw,bh)<=0: continue
        count[k]+=1
        yield dict(image_id=int(i),category_id=int(ids[k]),bbox=[x,y,bw,bh],score=float(s))

def process(cfg,source,split,db,det,signature):
    # 不同 split 使用不同数据库，即使 id 相同也完全隔离。中断后从最后一次提交继续。
    path=cfg.out/'flir_cache'/signature/(split+'.sqlite')
    path.parent.mkdir(exist_ok=True,parents=True)
    con=sqlite3.connect(path)
    try:
        con.execute('CREATE TABLE IF NOT EXISTS done (id INTEGER PRIMARY KEY)')
        con.execute('CREATE TABLE IF NOT EXISTS det (s REAL, line TEXT)')
        done={x[0] for x in con.execute('SELECT id FROM done')}
        thermal='thermal' in split
        for i,(w,h,fn) in db.items():
            if i in done: continue
            im=decode(io.BytesIO(source.read(fn)),thermal)
            require(im.shape[:2]==(h,w),f'{split} {fn} 元数据尺寸不一致')
            out=records(i,det(im),cfg.ids,w,h)
            con.executemany('INSERT INTO det VALUES (?,?)',((r['score'],json.dumps(r,allow_nan=False,separators=(',',':'))) for r in out))
            con.execute('INSERT INTO done VALUES (?)',(i,))
            done.add(i)
            if len(done)%50==0:
                con.commit()
                print(split,len(done),'/',len(db))
        con.commit()
        require(done==set(db),split)
        dst=path.with_suffix('.json')
        with dst.open('w',encoding='utf8') as f:
            f.write('[')
            for j,(line,) in enumerate(con.execute('SELECT line FROM det ORDER BY s DESC,rowid')):
                if j: f.write(',\n')
                f.write(line)
            f.write(']\n')
        return dst,sorted(done)
    finally: con.close()

def run(cfg):
    f=cfg.frozen()
    t=f['training']
    source=cfg.paths['flir']
    status=cfg.results/'flir_run.json'
    identity=provenance(cfg)
    sig=identity['signature']
    if status.exists() and cfg.zip.exists() and read(status)['signature']==sig:
        validate_local(cfg)
        return
    verify(cfg.device)
    files,seen={},{}
    environment=env(cfg.device)
    with zipfile.ZipFile(source) as z:
        infos=inventory(cfg,z)
        for b in BRANCH:
            net=Detector(cfg,b,t)
            for split,db in infos.items():
                if ('thermal' in split)!=(b=='IR'): continue
                files[split],seen[split]=process(cfg,z,split,db,net,sig)
            del net
    note='\n'.join([
        cfg.c['name']+' / '+cfg.c['model']+' / '+now(),
        'Actual model: '+t['options']['model']+'; M3FD six-class fine-tuning, COCO initialization.',
        'RGB splits -> RGB only. Thermal splits -> IR only (L replicated to RGB). No FLIR fitting or pairing.',
        *[b+' best SHA256 '+t[b]['sha256'] for b in BRANCH],
        'FLIR mapping '+str(dict(zip(cfg.names,cfg.ids))),
        'Uncovered: all remaining categories including bike, hydrant, sign, dog, skateboard, stroller, other vehicle.',
        'GPU '+environment['gpu']+'; CUDA '+environment['cuda']+'; FLIR FPS: 未测',
        'imgsz='+str(t['options']['imgsz'])+' '+str(f['predict']),
        'Absolute xywh, score >= 0.001, up to 100 per image per class. Empty predictions omitted.'])
    tmp=cfg.zip.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for k,p in files.items(): z.write(p,k+'.json')
        z.writestr('README.txt',note.encode('utf8'))
    stats=validate(tmp,infos,set(cfg.ids))
    tmp.replace(cfg.zip)
    write(status,dict(processed=seen,**identity,freeze_sha=sha(cfg.freeze),sha256=sha(cfg.zip),stats=stats))
    write(cfg.results/'submission_validation.json',dict(status='pass',time=now(),sha256=sha(cfg.zip),stats=stats))
    print('已验证',cfg.zip,stats)
if __name__=='__main__': run(Config())
