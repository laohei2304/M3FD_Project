"""COCOeval AP；另算阈值化 P/R，绝不以显示阈值截断 AP 输入。"""
import contextlib,io,math
from collections import Counter
import numpy as np
from utils import xywh,require
from fusion import overlap

def valid_mean(x):
    v=x[x>=0]
    return float(v.mean()) if len(v) else None

def coco(gt,rows,pred,names,quick=False,keep=False):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids=sorted(r['id'] for r in rows)
    require(set(ids)<=set(pred),"预测中缺少图像")
    det=[dict(image_id=i,category_id=k+1,bbox=xywh(b),score=float(s)) for i in ids for k,*b,s in pred[i]]
    with contextlib.redirect_stdout(io.StringIO()):
        g=COCO()
        g.dataset=gt
        g.createIndex()
        if det: d=g.loadRes(det)
        else:
            d=COCO()
            d.dataset=dict(images=gt['images'],categories=gt['categories'],annotations=[])
            d.createIndex()
        e=COCOeval(g,d,'bbox')
        e.params.imgIds=ids
        e.params.catIds=list(range(1,7))
        e.params.maxDets=[1,10,100]
        if quick:
            e.params.areaRng=e.params.areaRng[:1]
            e.params.areaRngLbl=['all']
        e.evaluate()
        e.accumulate()
    p=e.eval['precision'][:,:,:,:,-1]
    require(all(np.any(p[:,:,k,0]>=0) for k in range(6)),"某类无 GT，不能计算六类宏平均")
    metrics=dict(map=valid_mean(p[:,:,:,0]),map50=valid_mean(p[0,:,:,0]))
    if quick: return metrics
    metrics.update(ap50={n:valid_mean(p[0,:,k,0]) for k,n in enumerate(names)},
        ap={n:valid_mean(p[:,:,k,0]) for k,n in enumerate(names)},
        size={label:valid_mean(p[:,:,:,i]) for i,label in enumerate(e.params.areaRngLbl) if i},
        pr50=np.mean(p[0,:,:,0],axis=1).tolist())
    return metrics,prepare_boot(e) if keep else None

def matches(rows,pred):
    # 低分框不会改变高分框的贪心匹配，可共享整条阈值曲线
    totals=np.zeros(6,int)
    events=[]
    for x in rows:
        i=x['id']
        for k in range(6):
            g=np.array([b[1:] for b in x['boxes'] if b[0]==k],float).reshape(-1,4)
            totals[k]+=len(g)
            free=np.ones(len(g),bool)
            for _,*box,s in sorted((b for b in pred[i] if b[0]==k and b[-1]>=.05),key=lambda b:-b[-1]):
                tp=False
                if free.any():
                    v=overlap(box,g)
                    v[~free]=-1
                    j=int(v.argmax())
                    if v[j]>=.5:
                        tp=True
                        free[j]=False
                events.append((s,k,tp,i))
    return totals,events

def pr(rows,pred,names,threshold=None):
    totals,events=matches(rows,pred)
    require((totals>0).all(),'P/R 存在无 GT 类')
    by_score=sorted(events,reverse=True)
    tp=np.zeros(6,int)
    fp=tp.copy()
    j=0
    curve=[]
    for th in ([threshold] if threshold is not None else [i/100 for i in range(95,4,-1)]):
        while j<len(by_score) and by_score[j][0]>=th:
            _,k,hit,_=by_score[j]
            (tp if hit else fp)[k]+=1
            j+=1
        prec=tp/np.maximum(tp+fp,1)
        rec=tp/totals
        f=2*tp/(totals+tp+fp)
        curve.append(dict(threshold=th,P=float(prec.mean()),R=float(rec.mean()),macro_F1=float(f.mean()),
             errors={n:dict(tp=int(tp[k]),fp=int(fp[k]),fn=int(totals[k]-tp[k])) for k,n in enumerate(names)}))
    ans=max(curve,key=lambda d:d['macro_F1'])
    return {**ans,'curve':[{k:v for k,v in a.items() if k!='errors'} for a in curve]}

def diagnose(rows,pred,th):
    # 单独做类别无关的贪心定位匹配，用于混淆矩阵。最后一行/列表示背景。
    cm=np.zeros((7,7),int)
    failures=[]
    for x in rows:
        gt=x['boxes']
        boxes=np.array([g[1:] for g in gt]).reshape(-1,4)
        free=np.ones(len(gt),bool)
        fp=fn=wrong=0
        for k,*box,s in sorted(pred[x['id']],key=lambda b:-b[-1]):
            if s<th: continue
            v=overlap(box,boxes)
            v[~free]=-1
            if len(v) and v.max()>=.5:
                j=int(v.argmax())
                free[j]=False
                cm[gt[j][0],k]+=1
                wrong+=int(gt[j][0]!=k)
            else:
                cm[6,k]+=1
                fp+=1
        for j in np.where(free)[0]:
            cm[gt[j][0],6]+=1
            fn+=1
        if fp+fn+wrong:
            failures.append(dict(stem=x['stem'],fp=fp,fn=fn,wrong=wrong))
    return cm.tolist(),sorted(failures,key=lambda x:-(x['fp']+x['fn']+x['wrong']))

def prepare_boot(e):
    """从 COCOeval 保留逐图匹配，重采样时重新做全数据集置信度排序的累加。
    同分时用原始图像 ID 作为次序。相同图同分的多框按图像副本顺序重复。
    """
    n=len(e.params.imgIds)
    out=[]
    for k in range(6):
        start=k*len(e.params.areaRng)*n
        chunk=e.evalImgs[start:start+n]
        gt=np.array([0 if x is None else np.count_nonzero(x['gtIgnore']==0) for x in chunk])
        nonempty=[(i,x) for i,x in enumerate(chunk) if x is not None and len(x['dtScores'])]
        if not nonempty:
            out.append((gt,np.empty(0,int),np.zeros((10,0),bool),[]))
            continue
        idx=np.concatenate([np.full(len(x['dtScores']),i,int) for i,x in nonempty])
        scores=np.concatenate([x['dtScores'] for _,x in nonempty])
        order=np.argsort(-scores,kind='stable')
        require(not any(np.any(x['dtIgnore']) for _,x in nonempty),"bootstrap 仅适用于非 crowd、area=all")
        hits=np.concatenate([x['dtMatches']>0 for _,x in nonempty],axis=1)[:,order]
        idx=idx[order]
        s=scores[order]
        # 仅在同图同分框包含 TP 时需要修正副本排序
        runs=[]
        tied=(idx[1:]==idx[:-1])&(s[1:]==s[:-1])
        if tied.any():
            edges=np.diff(np.r_[0,tied.astype(int),0])
            for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]+1):
                if hits[:,a:b].any(): runs.append((a,b))
        out.append((gt,idx,hits,runs))
    return out

def boot_ap(data,mult):
    recall=np.linspace(0,1,101)
    aps=[]
    for gt,idx,hits,runs in data:
        n=int(gt@mult)
        if not n: continue
        weights=mult[idx]
        if runs:
            order=np.repeat(np.arange(len(idx)),weights)
            ends=weights.cumsum()
            for a,b in runs:
                j=ends[a]-weights[a]
                order[j:ends[b-1]]=np.tile(np.arange(a,b),weights[a])
            h=hits[:,order]
            rank=np.arange(1,len(order)+1)
            for match in h:
                seq=rank[match]
                aps.append(interp(seq,n,recall))
        else:
            # 每个重复 TP 的最后一个副本的 precision 最高
            end=weights.cumsum()
            for match in hits:
                use=match & (weights>0)
                t=weights[use].cumsum()
                precision=t/(end[use]+np.spacing(1))
                env=np.r_[np.maximum.accumulate(precision[::-1])[::-1],0.]
                aps.append(env[np.searchsorted(t/n,recall,side='left')].mean())
    return float(np.mean(aps))
def interp(ranks,n,recall):
    t=np.arange(1,len(ranks)+1)
    env=np.r_[np.maximum.accumulate((t/(ranks+np.spacing(1)))[::-1])[::-1],0.]
    return env[np.searchsorted(t/n,recall)].mean()

def bootstrap(a,b,ma,mb,n,count,seed):
    for data,m in ((a,ma),(b,mb)):
        require(abs(boot_ap(data,np.ones(n,int))-m)<1e-8,'bootstrap 与 COCOeval 不一致')
    rng=np.random.default_rng(seed)
    samples=[]
    for j in range(count):
        mult=np.bincount(rng.integers(0,n,n),minlength=n)
        samples.append(boot_ap(b,mult)-boot_ap(a,mult) if a is not b else 0.)
        if (j+1)%100==0: print('bootstrap',j+1,count)
    return dict(contrast='V2 - V1 mAP@0.5:0.95',seed=seed,n=count,delta=mb-ma,ci95=np.percentile(samples,[2.5,97.5]).tolist(),samples=samples)
