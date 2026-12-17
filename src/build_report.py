"""原位写入九表。未确认选图与未完成分析只允许出现在草稿中。"""
import subprocess,tempfile,re
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from utils import *
from visuals import SCENES,plots,tables,examples,fmt

KEYS=('2_1','2_2','3_v1','3_v2','4_3','4_4')
SHAPES=[(4,4),(1,1),(1,1),(2,6),(5,2),(5,2),(5,9),(4,4),(1,1)]
def shape(d):
    require([(len(t.rows),len(t.columns)) for t in d.tables]==SHAPES,'九张原表结构不一致')
def get_analysis(cfg,strict):
    if not cfg.analysis.exists():
        require(not strict,'缺 report_analysis.json')
        return {k:'待最终分析' for k in KEYS}
    a=read(cfg.analysis)
    require(isinstance(a,dict) and all(isinstance(a.get(k),str) and re.search('[一-鿿]',a[k]) for k in KEYS),'分析 JSON 必需六个中文字符串')
    for k in KEYS:
        require(not re.search('显著|大幅|明显|全面|充分证明|首次|SOTA|由于作者水平有限|待最终分析|填写说明',a[k]),'分析含禁词或占位 '+k)
    return a
def replace(p,text,pt=None):
    run=p.runs[0] if p.runs else p.add_run()
    for r in p.runs[1:]: r.text=''
    run.text=str(text)
    if pt:
        run.font.size=Pt(pt)
        run.font.color.rgb=RGBColor.from_string('1F3448')
    return p
def put(t,r,c,text,pt=9):
    cell=t.cell(r,c)
    for p in cell.paragraphs[1:]: p._p.getparent().remove(p._p)
    return replace(cell.paragraphs[0],text,pt)
def image(p,path,width):
    p.alignment=1
    p.add_run().add_picture(str(path),width=Cm(width))
    return p
def after(doc,t,text):
    p=doc.add_paragraph()
    t._tbl.addnext(p._p)
    replace(p,text,9)
    return p
def appendix(doc,cfg,stem,caption,width=16):
    p=image(doc.add_paragraph(),cfg.figures/stem,width)
    p.paragraph_format.keep_with_next=True
    q=replace(doc.add_paragraph(),caption,9)
    q.alignment=1
def row41(v,names):
    return [fmt(v['map50']),fmt(v['map']),*[fmt(v['ap50'][n]) for n in names]]
def val_text(r):
    return f"val  mAP@0.5 = {fmt(r['map50'])}，mAP@0.5:0.95 = {fmt(r['map'])}，P = {fmt(r['P'])}，R = {fmt(r['R'])}，FPS = {r['fps']:.2f}"
def costs(t,m):
    o=t['options']
    return [f"{m['params']/1e6:.3f} M",f"{m['gflops']:.2f}",o['batch'],t['requested']['lr0'],
        'auto → '+ '/'.join(t[b]['first']['optimizer'] for b in BRANCH)+('，余弦' if t['requested']['cos_lr'] else '，线性'),
        f"上限 {o['epochs']}，实跑 {t['RGB']['epochs_run']}/{t['IR']['epochs_run']}"]
def base(cfg,date):
    d=Document(cfg.paths['template'])
    shape(d)
    ps=d.paragraphs
    replace(ps[0],ps[0].text.replace('模板',''))
    replace(ps[1],f"实验项目名称：M3FD 双模态目标检测    |    实验日期：{date}    |    实验人：{cfg.c['name']}",10)
    replace(ps[8],"本章比较验证集结果。各模态单独训练，两个融合版本共享同一对分支权重。")
    replace(ps[10],"迭代版本：V2.0（按类别组分配融合权重）")
    replace(ps[13],"4.2 M3FD 典型困难场景定性检测效果对比")
    for j in [2,3,4,5,6,7,9,10,11,12,13,14]: ps[j].paragraph_format.keep_with_next=True
    for t in d.tables:
        for r in t.rows: r._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    return d

def empty(cfg):
    msg='未运行（命令：bash run.sh --stage all）'
    d=base(cfg,msg)
    for i,t in enumerate(d.tables):
        for j,row in enumerate(t.rows):
            for k,c in enumerate(row.cells):
                if ((i==0 and (k==3 or (j>=2 and k==1))) or i in (1,2,8) or
                    (i==3 and j) or (i in (4,5) and k) or (i in (6,7) and j and k)):
                    put(t,j,k,msg,8)
    d.add_heading('4.4 结果复核',2)
    d.add_paragraph('待最终分析')
    return d
def build(cfg):
    if not cfg.lock.exists() or read(cfg.lock)['status']!='complete':
        require(not cfg.a.final,'正式报告需要完成 eval')
        return empty(cfg)
    f=cfg.complete()
    a=get_analysis(cfg,cfg.a.final)
    t=f['training']
    o=t['options']
    audit=read(cfg.data/'audit.json')
    val=read(cfg.results/'metrics_val.json')
    sel=val['selection']
    test=read(cfg.results/'metrics_test.json')
    te=test['models']
    va=val['models']
    ci=test['bootstrap']
    plots(cfg,f,te)
    tables(cfg,sel,te)
    scene,fail=examples(cfg,cfg.rows('test'),te,cfg.a.final)
    d=base(cfg,read(cfg.lock)['finished'][:10])
    T=d.tables
    e=t['environment']
    sizes=[audit['split'][k]['n'] for k in ('train','val','test')]
    main=audit['dimensions'].get('1024x768',0)
    put(T[0],0,3,' / '.join(map(str,sizes))+'（'+'/'.join(f'{x/sum(sizes):.0%}' for x in sizes)+'）')
    put(T[0],1,3,f"1024×768 共 {main} 对，其他尺寸 {sum(sizes)-main} 对。输入 {o['imgsz']}，letterbox。")
    put(T[0],2,1,e['gpu'])
    put(T[0],2,3,e['cpu']+f"，{e['ram_GiB']} GiB")
    put(T[0],3,1,f"Python {e['python']}，PyTorch {e['versions']['torch']}，CUDA {e['cuda']}，Ultralytics {e['versions']['ultralytics']}")
    req=t['requested']
    put(T[0],3,3,f"{o['model']}，COCO 初始化，seed {cfg.c['seed']}，patience {req['patience']}，close_mosaic {req['close_mosaic']}，AMP {t['RGB']['first']['amp']}/{t['IR']['first']['amp']}，workers {o['workers']}。")
    x=f['params']
    note='V2 未超过 V1（负结果），沿用全局权重。' if f['negative'] else 'V2 在两半验证集上均超过 V1。'
    if va['V2'].get('reused_from')=='V1':
        note+='V2 复用 V1 的测速结果。'
    put(T[1],0,0,f"RGB 与三通道灰度红外按同名文件配对，分别送入 {o['model']}。每支按类别做 NMS，预测框还原至原图后按宽高归一化。融合后转回原图像素。{a['2_1']}",10)
    image(T[1].cell(0,0).add_paragraph(),cfg.figures/'architecture.png',15.5)
    put(T[2],0,0,f"按类别执行加权框融合（WBF）。同类框按模型权重与置信度的乘积降序入簇，按该乘积加权坐标。IoU 阈值 {x['V1']['iou']}。V1 红外权重 {x['V1']['ir']}，RGB 取补数。\n"
        f"V2 分组独立融合。A 组 People、Motorcycle、Lamp 的红外权重 {x['V2']['A']}，B 组 Car、Bus、Truck 为 {x['V2']['B']}。{note}{a['2_2']}",10)
    for j,v in enumerate(costs(t,te['V2'])): put(T[3],1,j,v,8.5)
    after(d,T[3],"参数与计算量为两支网络之和。批量和轮数按分支记录，顺序为 RGB / IR。lr0 为请求值，auto 可能覆盖，实际初始参数组学习率见附录。")
    for j,m in enumerate(('V1','V2')):
        u=T[4+j]
        v=va[m]
        put(u,0,1,('建立共享全局权重的决策级融合基线。' if not j else '检验不同类别组能否从不同模态权重获益。')+a['3_v'+str(j+1)])
        put(u,1,1,'网络结构改动：无。训练策略：两支独立微调，共用训练设置。验证集搜索全局 WBF 权重和 IoU。' if not j else '网络结构改动：无。共享 V1 分支权重，无新增训练，仅调整后处理 WBF 类别组权重。数据处理改动：无。')
        details='；'.join(f"{b} 峰值 {t[b]['peak_GiB']:.2f} GiB，单轮中位数 {t[b]['median_s']:.1f} s，验证 mAP 最高轮 {t[b]['best_val_map_epoch']}" for b in BRANCH)
        put(u,2,1,details+'。损失曲线见附录。' if not j else '复用 V1 的训练记录和显存测量，无新增 loss 曲线。')
        diff='基线，无上一版本。' if not j else f"相对 V1，ΔmAP50 = {v['map50']-va['V1']['map50']:+.4f}，ΔmAP50:95 = {v['map']-va['V1']['map']:+.4f}。{note}"
        put(u,3,1,val_text(v)+'。\n'+diff+'场景示例见 4.2。')
        er=v['errors']
        k=max(er,key=lambda n:er[n]['fn'])
        put(u,4,1,f"验证集阈值 {v['threshold']:.2f}，{k} 漏检 {er[k]['fn']} 个。绝对计数受类别频数影响。可结合尺寸分层检查漏检成因。")
    for i,m in enumerate(MODELS,1):
        for j,v in enumerate(row41(te[m],cfg.names),1): put(T[6],i,j,v,8)
    after(d,T[6],f"M3FD test 共 {test['n']} 对。COCOeval，area=all，每图每类 100 框，101 点插值。All 为六类宏平均，各类列为 AP@0.5。P/R 阈值见附录。{note}")
    for i,key in enumerate(SCENES,1):
        item=scene[key]
        if item['confirmed'] and item['stem']:
            put(T[7],i,0,T[7].cell(i,0).text+'\n'+item['stem']+('（阴天低对比度替代）' if item['substitute'] else ''),8)
            for j,b in enumerate(['RGB','IR','V2'],1):
                image(put(T[7],i,j,''),cfg.figures/f'{i}_{b}.png',3.9)
        else:
            for j in range(1,4): put(T[7],i,j,'未找到' if item['confirmed'] else '待人工确认')
    after(d,T[7],f"按亮度、亮区占比与反差、灰度标准差筛选 test 候选，需人工核实。右列为 V2，四模型全幅图见附录。显示阈值 {cfg.c['display']:.2f}，绿色虚线为 GT，橙色实线为预测及分数。")
    delta='，'.join(f"相对 {b} 为 {te['V2']['map']-te[b]['map']:+.4f}" for b in BRANCH)
    err=te['V2']['errors']
    worst=max(err,key=lambda n:err[n]['fn'])
    put(T[8],0,0,f"表 4.1 中 V2 的 test mAP@0.5:0.95 为 {te['V2']['map']:.4f}，{delta}。冻结阈值下，{worst} 漏检 {err[worst]['fn']} 个。下一步可按目标尺寸和遮挡程度复核该类样本。单次按图划分无法排除近邻帧相关性。{a['4_3']}",10)
    d.add_heading('4.4 验证集消融与不确定性',level=2)
    lo,hi=ci['ci95']
    boundary='区间包含 0，无法确定差异方向。' if lo<=0<=hi else '区间未包含 0，推断范围限于本次测试集的图像重采样。'
    d.add_paragraph(f"V1 在两半 val 的 mAP@0.5:0.95 分别为 {sel['baseline_halves'][0]:.4f}、{sel['baseline_halves'][1]:.4f}。{note}test 图像级配对 bootstrap 共 {ci['n']} 次，seed {ci['seed']}。V2 − V1 的 ΔmAP@0.5:0.95 为 {ci['delta']:+.5f}，95% CI [{lo:+.5f}, {hi:+.5f}]。{boundary}{a['4_4']}")
    appendix(d,cfg,'ablation.png','表 4.4a　V2 验证集分组权重搜索。仅两半均优于 V1 的组合可入选。')
    appendix(d,cfg,'baseline.png','表 4.4b　V1 验证集全局权重搜索。以全量 val 的 mAP@0.5:0.95 选参。')
    d.add_heading('附录 A　按类别、尺寸和成本复核',1)
    appendix(d,cfg,'ap.png','表 A1　test 分类及 COCO 尺寸分层 AP@0.5:0.95。无有效真值时以短横线表示。')
    appendix(d,cfg,'cost.png','表 A2　test 宏平均 P/R 与验证集测得的推理成本。')
    precision='FP16' if f['predict']['half'] else 'FP32'
    d.add_paragraph(f"逐图逐类按分数降序匹配，IoU ≥ 0.5。阈值在 val 的 0.05 到 0.95 间按 0.01 步长最大化六类 F1 均值。FPS 使用 {val['environment']['gpu']}，{precision}，输入 {o['imgsz']}，batch=1。预热 10 次后对 50 次同步时延取中位数再取倒数。计入预处理、前向、NMS、回传与适用的 WBF，排除读盘解码。THOP 统计前向，GFLOPs 按两倍 GMAC 计，未计后处理。")
    appendix(d,cfg,'errors.png','表 A3　冻结阈值下的 test 误检 / 漏检数，按类独立匹配。')
    d.add_heading('附录 B　训练与诊断曲线',1)
    appendix(d,cfg,'training.png','图 B1　分支训练损失与验证集 mAP。两版融合共享训练曲线。')
    appendix(d,cfg,'pr.png','图 B2　test 六类平均插值 PR 曲线。重合曲线可能相互遮盖。')
    appendix(d,cfg,'confusion.png','图 B3　V2 混淆矩阵。按位置跨类别贪心匹配，BG 表示背景。',13)
    d.add_heading('附录 C　场景和失败案例',1)
    for i,key in enumerate(SCENES,1):
        item=scene[key]
        if item['confirmed'] and item['stem']:
            appendix(d,cfg,f'scene{i}.jpg',key+'　'+item['stem']+('（替代）' if item['substitute'] else '')+'。上排 RGB、IR，下排 V1、V2。')
    for j,r in enumerate(fail):
        appendix(d,cfg,f'fail{j}.jpg',f"案例 {j+1}　{r['stem']}，左 GT、右 {r['model']}，冻结阈值 {r['threshold']:.2f}。按图 B3 口径，背景误检 {r['fp']}，未匹配真值 {r['fn']}，类别错配 {r['wrong']}。")
    if len(fail)<3: d.add_paragraph(f'可核实的独立失败样本只有 {len(fail)} 张。')
    d.add_heading('附录 D　来源与复现',1)
    d.add_paragraph("输出根目录内，data/audit.json 和 data/split.json 记录审计与划分。results/metrics_val.json、metrics_test.json、bootstrap.json 对应选参、测试与区间。results/test_eval_manifest.json 和 TEST_ACCESS_LOG.md 记录访问。FLIR 无标签，仅用于独立推理。")
    d.add_paragraph('划分 SHA256　'+t['split'])
    if 'init_sha' in o: d.add_paragraph('共同初始化 SHA256　'+o['init_sha'])
    if audit.get('warnings'): d.add_paragraph('数据核对提示　'+'。'.join(audit['warnings']))
    for b in BRANCH:
        d.add_paragraph(f"{b}　weights/{b}/results.csv 与 epochs.json。初始学习率组 {t[b]['first']['initial_lr']}。best.pt SHA256　{t[b]['sha256']}")
    for step in t['history']: d.add_paragraph(f"同步调整 {step['reason']}，{step['before']['model']} → {step['after']['model']}，batch {step['after']['batch']}，尺寸 {step['after']['imgsz']}，轮数上限 {step['after']['epochs']}，workers {step['after']['workers']}。")
    d.add_paragraph('复现命令　bash install.sh → bash run.sh --stage all → 核对场景并写入分析 → bash run.sh --stage report --final → bash run.sh --stage validate --final。配置快照见 logs/effective.yaml。')
    return d

def run(cfg):
    d=build(cfg)
    shape(d)
    with tempfile.TemporaryDirectory(dir=cfg.docs) as tmp:
        root=Path(tmp)
        file=root/cfg.doc.name
        d.save(file)
        subprocess.run([cfg.c['office'],'-env:UserInstallation='+(root/'lo').as_uri(),'--headless','--convert-to','pdf','--outdir',str(root),str(file)],check=True,timeout=240)
        pdf=file.with_suffix('.pdf')
        require(pdf.exists() and pdf.stat().st_size>500,'PDF 转换失败')
        from validate_report import run as validate, report_receipt, validate_doc
        # 在发布前验证新文件。校验命令只能比较，不能为旧 PDF 重新签发清单。
        if cfg.lock.exists() and read(cfg.lock)['status']=='complete':
            validate_doc(Document(file),cfg,read(cfg.results/'metrics_test.json'),
                         read(cfg.results/'metrics_val.json'),cfg.complete()['training'],cfg.a.final)
        else:
            validate_doc(Document(file),cfg,final=cfg.a.final)
        receipt=report_receipt(cfg,file,pdf)
        file.replace(cfg.doc)
        pdf.replace(cfg.doc.with_suffix('.pdf'))
        write(cfg.results/'figure_manifest.json',receipt)
    validate(cfg)
if __name__=='__main__': run(Config())
