import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image,ImageDraw,ImageFont
from utils import *

SCENES=['Night','Glare / Challenge','Overcast / Haze']
COLORS=['#315480','#c36527','#23867b','#8b4e89']
def fmt(v):
    return '—' if v is None else f'{v:.4f}'
def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=175,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def architecture(cfg,f):
    size=f['training']['options']['imgsz']
    model=f['training']['options']['model']
    p=f['params']
    fig,ax=plt.subplots(figsize=(10,3.5))
    ax.set(xlim=(0,10),ylim=(0,3.5))
    ax.axis('off')
    def node(x,y,w,s,color):
        ax.add_patch(FancyBboxPatch((x,y),w,.9,boxstyle='round,pad=.04,rounding_size=.09',fc=color,ec='none'))
        ax.text(x+w/2,y+.45,s,ha='center',va='center',color='white',fontsize=10)
    def arrow(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#40546b',lw=1.6))
    for i,b in enumerate(['Visible RGB','IR (gray x 3)']):
        y=2.25-i*1.85
        node(.1,y,1.75,f'{b}\nletterbox {size}',COLORS[i])
        node(2.35,y,2.1,model+'\nNMS / original xyxy',COLORS[i])
        arrow((1.85,y+.45),(2.35,y+.45))
        arrow((4.45,y+.45),(5.15,1.75))
    node(5.15,1.3,2.35,"Class-aware WBF\nnormalized xyxy\nIoU "+str(p['V1']['iou']),COLORS[2])
    for j,s in enumerate([f"V1   IR = {p['V1']['ir']}",f"V2   A = {p['V2']['A']}\nB = {p['V2']['B']} (IR)"]):
        y=2.25-j*1.85
        node(8,y,1.9,s,COLORS[2+j])
        arrow((7.5,1.75),(8,y+.45))
    ax.text(6.3,.35,'Output: original pixels',ha='center',fontsize=10)
    save(fig,cfg.figures/'architecture.png')
def plots(cfg,f,test):
    architecture(cfg,f)
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for name,color in zip(BRANCH,COLORS):
        with open(cfg.weights/name/'results.csv') as fh:
            rows=[{k.strip():float(v) for k,v in x.items() if k and v.strip()} for x in csv.DictReader(fh)]
        for ax,key in zip(axes.flat,['train/box_loss','train/cls_loss','train/dfl_loss','metrics/mAP50-95']):
            k=next(k for k in rows[0] if k.startswith(key))
            ax.plot([r['epoch'] for r in rows],[r[k] for r in rows],label=name,color=color)
            ax.set(title=k,xlabel='Epoch')
            ax.grid(alpha=.2)
            ax.legend()
    save(fig,cfg.figures/'training.png')
    fig,ax=plt.subplots(figsize=(8,4))
    for m,color,style in zip(MODELS,COLORS,['-','-','-','--']):
        ax.plot(np.linspace(0,1,101),test[m]['pr50'],style,label=m,color=color)
    ax.set(xlabel='Recall',ylabel='Interpolated precision',title='Test   /   macro PR   /   IoU 0.50',xlim=(0,1),ylim=(0,1.02))
    ax.grid(alpha=.2)
    ax.legend()
    save(fig,cfg.figures/'pr.png')
    fig,ax=plt.subplots(figsize=(7.4,5.4))
    cm=np.array(test['V2']['confusion'])
    ax.imshow(np.log1p(cm),cmap='Blues')
    for (i,j),x in np.ndenumerate(cm):
        ax.text(j,i,str(x),ha='center',va='center',color='white' if np.log1p(x)>.6*np.log1p(cm.max()) else 'black')
    labels=cfg.names+['BG']
    ax.set_xticks(range(7),labels,rotation=25,ha='right')
    ax.set_yticks(range(7),labels)
    ax.set(xlabel='Prediction',ylabel='Ground truth',title='V2   /   test   /   counts (log color)')
    save(fig,cfg.figures/'confusion.png')
def numbers_table(cfg,stem,headers,lines):
    fig,ax=plt.subplots(figsize=(10,.39*(len(lines)+1)+.15))
    ax.axis('off')
    table=ax.table(cellText=lines,colLabels=headers,cellLoc='center',bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (i,j),cell in table.get_celld().items():
        cell.set_facecolor('#193c60' if not i else '#e5eef6' if i%2 else '#f6f9fc')
        cell.set_edgecolor('white')
        if not i: cell.set_text_props(color='white',weight='bold')
    save(fig,cfg.figures/(stem+'.png'))

def tables(cfg,s,test):
    rows=[]
    for m in MODELS:
        r=test[m]
        rows.append([m,*[fmt(r['ap'][n]) for n in cfg.names],*[fmt(r['size'][k]) for k in ['small','medium','large']]])
    numbers_table(cfg,'ap',['Model',*cfg.names,'Small','Medium','Large'],rows)
    rows=[]
    for m in MODELS:
        r=test[m]
        rows.append([m,fmt(r['P']),fmt(r['R']),fmt(r['threshold']),f"{r['fps']:.2f}",f"{r['params']/1e6:.3f}",f"{r['gflops']:.2f}"])
    numbers_table(cfg,'cost',['Model','P','R','Threshold','FPS','Params (M)','GFLOPs'],rows)
    rows=[]
    for m in MODELS:
        e=test[m]['errors']
        rows.append([m,*[f"{e[n]['fp']} / {e[n]['fn']}" for n in cfg.names],f"{sum(v['fp'] for v in e.values())} / {sum(v['fn'] for v in e.values())}"])
    numbers_table(cfg,'errors',['FP / FN',*cfg.names,'Total'],rows)
    grid=[[v['params']['A'],v['params']['B'],*map(fmt,v['halves']),fmt(v['mean']),'pass' if v['passes'] else '-'] for v in s['V2']]
    numbers_table(cfg,'ablation',['IR (A)','IR (B)','Half 1','Half 2','Mean','Both > V1'],grid)
    grid=[[v['params']['ir'],v['params']['iou'],fmt(v['map50']),fmt(v['map'])] for v in s['V1']]
    numbers_table(cfg,'baseline',['IR','IoU','mAP50','mAP50-95'],grid)

def picture(cfg,row,b='RGB'):
    with Image.open(cfg.img(b,row)) as im: return (im.convert('L') if b=='IR' else im).convert('RGB')
def candidates(cfg,rows):
    metrics={}
    for r in rows:
        im=picture(cfg,r)
        im.thumbnail((320,240))
        v=np.array(im.convert('L'),dtype=float)
        bright=float((v>=245).mean())
        metrics[r['stem']]=[float(v.mean()),float(v.std()),bright,float(np.percentile(v,99)-np.median(v))]
    priorities=[lambda x:x[0],lambda x:-(x[2]*100+min(x[3],160)*.35),lambda x:x[1]+abs(x[0]-145)*.25]
    listing={}
    for j,(label,key) in enumerate(zip(SCENES,priorities)):
        top=sorted(rows,key=lambda r:key(metrics[r['stem']]))[:16]
        listing[label]=[r['stem'] for r in top]
        sheet=Image.new('RGB',(4*300,4*220),'#162638')
        d=ImageDraw.Draw(sheet)
        for k,r in enumerate(top):
            im=picture(cfg,r)
            im.thumbnail((296,188))
            x,y=(k%4)*300,(k//4)*220
            sheet.paste(im,(x,y))
            d.text((x+3,y+190),r['stem'],fill='white',font=ImageFont.load_default(size=17))
        sheet.save(cfg.figures/f'contact_{j+1}.jpg',quality=94)
    write(cfg.results/'scene_candidates.json',dict(fields=['mean','std','fraction_ge245','p99_minus_median'],values=metrics,top=listing))
    if not cfg.choice.exists():
        write(cfg.choice,{k:dict(stem=None,confirmed=False,substitute=False) for k in SCENES})

def scene_choices(cfg,rows,final=False):
    choices=read(cfg.choice)
    valid={r['stem'] for r in rows}
    require(set(choices)==set(SCENES),'场景键错误')
    for k,d in choices.items():
        require(d['stem'] is None or d['stem'] in valid,'选择不在 test 内 '+k)
        require(type(d['confirmed']) is bool and type(d['substitute']) is bool,'场景确认格式')
        require(not d['substitute'] or (k==SCENES[-1] and d['stem']),'仅允许低对比度阴天替代')
        if final: require(d['confirmed'],'需人工核实 '+k)
    return choices

def panel(cfg,row,preds,model,threshold,gt=True):
    im=picture(cfg,row,'IR' if model=='IR' else 'RGB')
    d=ImageDraw.Draw(im)
    font=ImageFont.load_default(size=max(12,im.width//64))
    if gt:
        for k,x,y,r,b in row['boxes']:
            for a in range(int(x),int(r),10):
                for yy in [y,b]: d.line((a,yy,min(a+6,r),yy),fill='#73ff73',width=2)
            for a in range(int(y),int(b),10):
                for xx in [x,r]: d.line((xx,a,xx,min(a+6,b)),fill='#73ff73',width=2)
            if model=='GT': d.text((x,y),cfg.names[k],fill='#73ff73',font=font,stroke_width=1,stroke_fill='black')
    if model!='GT':
        for k,x,y,r,b,s in reversed(preds[model][str(row['id'])]):
            if s<threshold: continue
            d.rectangle([x,y,r,b],outline='#ff7043',width=2)
            d.text((min(x,max(0,im.width-140)),max(0,y-font.size-3)),f'{cfg.names[k]} {s:.2f}',font=font,fill='#ffcf75',stroke_width=2,stroke_fill='black')
    out=Image.new('RGB',(im.width,im.height+28),'#142c44')
    out.paste(im,(0,28))
    d=ImageDraw.Draw(out)
    d.text((6,3),f"{row['stem']}   {model}"+('' if model=='GT' else f'   score >= {threshold:.2f}'),fill='white',font=ImageFont.load_default(size=16))
    return out

def grid(ims,cols):
    w,h=ims[0].size
    result=Image.new('RGB',(cols*w,math.ceil(len(ims)/cols)*h),'white')
    for j,im in enumerate(ims): result.paste(im,(j%cols*w,j//cols*h))
    return result

def examples(cfg,rows,test,final=False):
    if not cfg.choice.exists() or not all((cfg.figures/f'contact_{j}.jpg').exists() for j in range(1,4)): candidates(cfg,rows)
    choices=scene_choices(cfg,rows,final)
    by={r['stem']:r for r in rows}
    pred=read(cfg.results/'test_predictions.json')
    for i,key in enumerate(SCENES,1):
        c=choices[key]
        if not (c['confirmed'] and c['stem']): continue
        r=by[c['stem']]
        for b in BRANCH: picture(cfg,r,b).save(cfg.figures/f'{i}_{b}.png')
        views=[panel(cfg,r,pred,m,cfg.c['display']) for m in MODELS]
        views[-1].save(cfg.figures/f'{i}_V2.png')
        grid(views,2).save(cfg.figures/f'scene{i}.jpg',quality=96)
    failures=[]
    seen=set()
    for m in reversed(MODELS):
        for case in test[m]['failures']:
            if len(failures)>=3: break
            if case['stem'] in seen: continue
            seen.add(case['stem'])
            r=by[case['stem']]
            th=test[m]['threshold']
            ims=[panel(cfg,r,pred,n,th) for n in ['GT',m]]
            grid(ims,2).save(cfg.figures/f'fail{len(failures)}.jpg',quality=96)
            failures.append(dict(**case,model=m,threshold=th))
    write(cfg.results/'failure_cases.json',failures)
    return choices,failures
