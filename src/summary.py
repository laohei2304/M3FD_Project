"""仅导出紧凑、可回传的本地实测结果。"""
from utils import *

def run(cfg,error=''):
    lines=['# M3FD / '+cfg.c['name']+' / '+cfg.c['model']]
    issues=[]
    def item(label,v):
        lines.append(label+' '+json.dumps(v,ensure_ascii=False,separators=(',',':')))
    def fetch(name):
        p=cfg.results/(name+'.json')
        return read(p) if p.exists() else {}
    if (cfg.data/'audit.json').exists():
        a=read(cfg.data/'audit.json')
        item('审计',{k:v for k,v in a.items() if k!='source'})
        issues.extend(a.get('warnings',[]))
    else: issues.append('缺数据审计')
    t=fetch('training')
    if t:
        item('训练环境',t['environment'])
        item('初始请求',t['requested'])
        item('实际计划',t['options'])
        item('调整历史',t['history'])
        item('split SHA',t['split'])
        for b in BRANCH: item(b,t[b])
    item('类别顺序',cfg.names)
    item('分组与映射',cfg.classes)
    item('推理',cfg.c['predict'])
    lines.append('AP / map 指 IoU 0.50:0.95。ap50 和 ap 按类。P/R 使用 val 冻结阈值，FPS 为 val 端到端（已解码输入）。')
    manifest={}
    test_ok=False
    try:
        manifest=fetch('test_eval_manifest')
        if not isinstance(manifest,dict): manifest={}
        if manifest.get('status')=='complete':
            require('metrics_test.json' in manifest.get('artifacts',{}),'缺少 test 指标摘要')
            cfg.complete()
            test_ok=True
    except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError) as exc:
        issues.append('test 校验失败，已隐藏旧结果 '+str(exc)[:160])
    for key in ['val','test']:
        if key=='test' and not test_ok: continue
        x=fetch('metrics_'+key)
        if not x:
            issues.append(key+' 未完成')
            continue
        item(key+' n',x['n'])
        if 'environment' in x: item(key+' 环境',x['environment'])
        for m in MODELS:
            v=x['models'][m]
            item(key+' '+m,{k:r for k,r in v.items() if k not in ('curve','pr50','confusion','failures','ms')})
        if 'selection' in x:
            s=x['selection']
            item('WBF、分半基线与结论',{k:v for k,v in s.items() if k not in ('V1','V2','half_ids')})
            for m in ['V1','V2']:
                for r in s[m]: item(m+' 消融',r)
        if 'bootstrap' in x: item('配对 bootstrap',x['bootstrap'])
    item('测试状态','complete' if test_ok else ('校验失败' if manifest.get('status')=='complete' else manifest.get('status','未运行')))
    if 'environment' in manifest: item('测试环境',manifest['environment'])
    if 'finished' in manifest: item('测试完成',manifest['finished'])
    if not test_ok: issues.append('test 未通过，已隐藏 test 相关内容')
    for name in ('failure_cases','scenes','submission_validation','report_validation'):
        if not test_ok and name!='submission_validation': continue
        item(name,fetch(name) or '未生成')
    if not fetch('submission_validation'): issues.append('提交未校验')
    if not test_ok or fetch('report_validation').get('status')!='final': issues.append('报告尚未通过正式校验')
    if not cfg.analysis.exists(): issues.append('待最终分析')
    if not test_ok or not fetch('scenes') or not all(c['confirmed'] for c in fetch('scenes').values()): issues.append('待人工核对场景')
    if error: issues.append(error[-300:])
    item('待修问题',issues)
    require(len(lines)<=150,'摘要过长')
    write(cfg.results/'METRICS_FOR_CHAT.md','\n'.join(lines)+'\n')
