import re
from docx import Document
from utils import *
from build_report import shape,get_analysis,row41,val_text,costs,KEYS
from visuals import scene_choices

def validate_doc(d,cfg,test=None,val=None,t=None,final=False):
    shape(d)
    T=d.tables
    txt='\n'.join(p.text for p in d.paragraphs)+'\n'+'\n'.join(c.text for table in T for row in table.rows for c in row.cells)
    require('模板' not in d.paragraphs[0].text and cfg.c['name'] in d.paragraphs[1].text,'标题或实验人错误')
    require(not re.search(r'\[\s*(填写|粘贴|YYYY)|填写说明|【填写|粘贴对应|实验人：\s*\[',txt),'模板占位残留')
    require([c.text.strip() for c in T[6].rows[0].cells[3:]]==cfg.names,'4.1 类别顺序')
    if test is None:
        require(not final and '未运行（命令' in txt,'缺测试指标')
        return
    for i,m in enumerate(MODELS,1):
        require([c.text.strip() for c in T[6].rows[i].cells[1:]]==row41(test['models'][m],cfg.names),'4.1 数字不符 '+m)
    for j,m in enumerate(['V1','V2']):
        require(val_text(val['models'][m]) in T[4+j].cell(3,1).text,'第三章 val 错误 '+m)
    require('数据处理改动：无' in T[5].cell(1,1).text,'V2 数据处理')
    require([c.text.strip() for c in T[3].rows[1].cells]==list(map(str,costs(t,test['models']['V2']))),'2.3 指标错误')
    require(str(test['n'])+' 对' in txt and '4.4' in txt,'缺 test 口径或 4.4')
    lo,hi=test['bootstrap']['ci95']
    require(f'[{lo:+.5f}, {hi:+.5f}]' in txt,'CI 不一致')
    if val['selection']['negative']: require('V2 未超过 V1（负结果）' in txt,'缺负结果标记')
    if final:
        require(not re.search('待最终分析|未运行|待人工确认|填写|粘贴|显著|大幅|明显|全面|充分证明|首次|SOTA',txt),'正式稿含占位或禁词')
        a=get_analysis(cfg,True)
        require(all(a[k] in txt for k in KEYS),'分析没有同步至文档')
        choices=scene_choices(cfg,cfg.rows('test'),True)
        for c in choices.values():
            if c['stem']: require(c['stem'] in txt,'场景未同步')
        n=sum(bool(c['stem']) for c in choices.values())
        require(len(d.inline_shapes)>=9+4*n+min(3,len(test['models']['V2']['failures'])),'缺插图')
def report_receipt(cfg,doc,pdf):
    import zipfile,hashlib
    with pdf.open('rb') as f:
        require(f.read(5)==b'%PDF-' and pdf.stat().st_size>500,'PDF 文件错误')
    sources={p.name:sha(p) if p.exists() else None for p in
             [cfg.freeze,cfg.lock,cfg.analysis,cfg.choice,cfg.results/'metrics_val.json',
              cfg.results/'metrics_test.json',cfg.results/'failure_cases.json']}
    figures={}
    if cfg.lock.exists() and read(cfg.lock)['status']=='complete':
        names=['architecture.png','ablation.png','baseline.png','ap.png','cost.png','errors.png',
               'training.png','pr.png','confusion.png']
        from visuals import SCENES
        choices=read(cfg.choice)
        for i,key in enumerate(SCENES,1):
            item=choices[key]
            if item['confirmed'] and item['stem']:
                names.extend([f'{i}_{b}.png' for b in ('RGB','IR','V2')]+[f'scene{i}.jpg'])
        names.extend(f'fail{i}.jpg' for i in range(len(read(cfg.results/'failure_cases.json'))))
        figures={name:sha(cfg.figures/name) for name in names}
        with zipfile.ZipFile(doc) as z:
            media={hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.startswith('word/media/')}
        require(set(figures.values())<=media,'附图与 DOCX 嵌入内容不一致')
    return dict(docx=sha(doc),pdf=sha(pdf),sources=sources,figures=figures,display=cfg.c['display'])

def verify_receipt(cfg):
    expected=read(cfg.results/'figure_manifest.json')
    actual=report_receipt(cfg,cfg.doc,cfg.doc.with_suffix('.pdf'))
    require(expected==actual,'DOCX、PDF、指标或图表有变更，请重新生成报告')

def run(cfg):
    d=Document(cfg.doc)
    if cfg.lock.exists() and read(cfg.lock)['status']=='complete':
        t=cfg.complete()['training']
        validate_doc(d,cfg,read(cfg.results/'metrics_test.json'),read(cfg.results/'metrics_val.json'),t,cfg.a.final)
    else: validate_doc(d,cfg,final=cfg.a.final)
    pdf=cfg.doc.with_suffix('.pdf')
    verify_receipt(cfg)
    status='final' if cfg.a.final else 'draft'
    write(cfg.results/'report_validation.json',dict(status=status,time=now(),docx=sha(cfg.doc),pdf=sha(pdf)))
    print('报告校验通过',status,cfg.doc)
if __name__=='__main__': run(Config())
