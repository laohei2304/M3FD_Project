"""Class-aware weighted boxes fusion. 行结构 [class, x1,y1,x2,y2,score]。"""
import numpy as np
from utils import require

def overlap(box,boxes):
    a=np.asarray(box)
    b=np.asarray(boxes).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(1)
    return inter/np.maximum(1e-15,np.prod(a[2:]-a[:2])+np.prod(b[:,2:]-b[:,:2],axis=1)-inter)

def wbf(inputs,weights,iou_thr):
    """归一化 xyxy。平均置信度乘 min(分支数,簇内框数)/权重和，等价于标准 avg WBF。"""
    require(len(inputs)==len(weights)>0 and min(weights)>0,'weight')
    grouped={}
    for boxes,w in zip(inputs,weights):
        for k,x,y,r,b,s in boxes:
            require(0<=x<r<=1 and 0<=y<b<=1 and 0<s<=1,'WBF bbox')
            grouped.setdefault(int(k),[]).append((s*w,(x,y,r,b)))
    out=[]
    for k,values in grouped.items():
        n=len(values)
        boxes=np.empty((n,4))
        areas=np.empty(n)
        score=np.zeros(n)
        count=np.zeros(n,int)
        m=0
        for sw,box in sorted(values,key=lambda z:-z[0]):
            i=m
            if m:
                x,y,r,b=box
                bb=boxes[:m]
                inter=np.maximum(0,np.minimum(bb[:,2],r)-np.maximum(bb[:,0],x))*np.maximum(0,np.minimum(bb[:,3],b)-np.maximum(bb[:,1],y))
                ious=inter/np.maximum(areas[:m]+(r-x)*(b-y)-inter,1e-18)
                j=int(ious.argmax())
                if ious[j]>iou_thr: i=j
            if i==m:
                boxes[i]=box
                m+=1
            else:
                boxes[i]=(boxes[i]*score[i]+np.asarray(box)*sw)/(score[i]+sw)
            x,y,r,b=boxes[i]
            areas[i]=(r-x)*(b-y)
            score[i]+=sw
            count[i]+=1
        for j in range(m):
            conf=score[j]*min(len(weights),count[j])/(count[j]*sum(weights))
            out.append([k,*boxes[j].clip(0,1).tolist(),min(float(conf),1.)])
    return sorted(out,key=lambda r:-r[-1])

def fuse_pair(rgb,ir,width,height,classes,param,only=None):
    # 各组独立调用时仅使用该组的标量权重
    def norm(pred,group):
        return [[k,x/width,y/height,r/width,b/height,s] for k,x,y,r,b,s in pred
                if group is None or classes[int(k)]['group']==group]
    def apply(group,wt):
        return wbf([norm(rgb,group),norm(ir,group)],[1-wt,wt],param['iou'])
    if 'ir' in param: fused=apply(None,param['ir'])
    else: fused=[row for g in ([only] if only else ['A','B']) for row in apply(g,param[g])]
    return sorted([[k,x*width,y*height,r*width,b*height,s] for k,x,y,r,b,s in fused],key=lambda x:-x[-1])
