"""在 M3FD_Project 根目录用虚拟环境的 Python 执行。只更新哈希清单中的 .py 文件。"""
import argparse,contextlib,fcntl,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
FILES=json.loads((HERE/'hashes.json').read_text())
BACK=ROOT/'.e1-backup'
def need(ok,s):
    if not ok: raise SystemExit('E1 停止：'+s)
def sha(p):
    if not p.exists(): return None
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def states():
    current=[]
    for rel,pair in FILES.items():
        p=ROOT/rel
        need(p.parent in (ROOT/'src',ROOT/'tests') and p.suffix=='.py' and p.resolve()==p,rel)
        h=sha(p)
        need(h in pair,rel+' 与 A1/E1 均不一致，已保护本地改动')
        current.append(pair.index(h))
    need(len(set(current))==1,'源文件混合版本，请先检查备份')
    return current[0]

@contextlib.contextmanager
def idle(out):
    # 已有 run.sh 的锁用只读方式打开，绝不截断或创建输出。
    lock=out/'logs/pipeline.lock'
    with contextlib.ExitStack() as stack:
        descriptors=[stack.enter_context((ROOT/'src/utils.py').open('rb'))]
        if lock.exists(): descriptors.append(stack.enter_context(lock.open('rb')))
        for f in descriptors:
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: raise SystemExit('E1 已拒绝，训练或其他流水线仍在运行。请等进程自然退出。')
        yield

def replace_from(src,target):
    if not src.exists():
        target.unlink(missing_ok=True)
        return
    fd,raw=tempfile.mkstemp(dir=target.parent,prefix='.e1-')
    os.close(fd)
    tmp=Path(raw)
    try:
        shutil.copy2(src,tmp)
        tmp.replace(target)
    finally: tmp.unlink(missing_ok=True)

def check_copy(path,idx):
    for rel,pair in FILES.items():
        need(sha(path/rel)==pair[idx],'校验失败 '+str(path/rel))

def apply(current,desired):
    if current==desired:
        print('已是目标版本，无改动。')
        return
    with tempfile.TemporaryDirectory(prefix='m3fd-e1-') as temp:
        stage=Path(temp)/'new'
        undo=Path(temp)/'prev'
        for name in ('src','tests'):
            (stage/name).mkdir(parents=True)
            (undo/name).mkdir(parents=True)
        for rel in FILES:
            if (ROOT/rel).exists():
                shutil.copy2(ROOT/rel,undo/rel)
                if desired: shutil.copy2(ROOT/rel,stage/rel)
        check_copy(undo,current)
        if desired:
            need(shutil.which('patch'),'需要 Linux patch 命令')
            subprocess.run(['patch','--batch','--forward','--fuzz=0','-p1','-i',str(HERE/'changes.diff')],cwd=stage,check=True)
            check_copy(stage,1)
            subprocess.run([sys.executable,'-m','py_compile',*[str(stage/n) for n in FILES]],check=True)
            if not BACK.exists(): shutil.copytree(undo,BACK)
            check_copy(BACK,0)
        else:
            stage=BACK
            check_copy(stage,0)
        check_copy(ROOT,current)
        changed=[]
        try:
            for rel in FILES:
                changed.append(rel)
                replace_from(stage/rel,ROOT/rel)
            check_copy(ROOT,desired)
        except BaseException:
            for rel in reversed(changed): replace_from(undo/rel,ROOT/rel)
            raise
        print('E1 已应用，原文件保存在 .e1-backup/' if desired else '已恢复 A1 源码，已保留备份。')

def verify_run(out):
    # 不实例化 Config，不创建目录，不执行 prepare、train、eval。
    sys.path.insert(0,str(ROOT/'src'))
    from prepare_data import verify_export
    from utils import training_records
    n=verify_export(out/'data')
    print('导出文件与划分一致，共',n,'对')
    info=json.loads((out/'results/training.json').read_text())
    need(sha(out/'data/split.json')==info['split'],'与训练所用划分不一致')
    for b in ('RGB','IR'):
        folder=out/'weights'/b
        need(sha(folder/'best.pt')==info[b]['sha256'],b+' best.pt 摘要不一致')
        for name,h in info[b]['sources'].items(): need(sha(folder/name)==h,b+' '+name+' 摘要不一致')
        training_records(folder,info['options']['epochs'],info[b])
        print(b,'训练记录核验通过，轮数',info[b]['epochs_run'])

def main():
    need((ROOT/'src/utils.py').is_file() and (ROOT/'configs/default.yaml').is_file(),'请从 M3FD_Project 根目录执行')
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    for name in ('check','apply','rollback','verify-run','test'):
        group.add_argument('--'+name,action='store_true')
    p.add_argument('--output',help='使用训练时 --set paths.output 指定的相同目录')
    a=p.parse_args()
    import yaml
    out=Path(a.output or yaml.safe_load((ROOT/'configs/default.yaml').read_text())['paths']['output']).resolve()
    with idle(out):
        current=states()
        print('检测到',('A1','E1')[current],'版本，流水线锁空闲。')
        if a.check: return
        if a.apply or a.rollback:
            apply(current,int(a.apply))
            return
        need(current==1,'请先应用补丁')
        if a.verify_run: verify_run(out)
        if a.test:
            import unittest
            suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
            r=unittest.TextTestRunner(verbosity=2).run(suite)
            need(r.wasSuccessful() and r.testsRun>=24 and not r.skipped,'需要 24 项全部通过，包括 pycocotools')
if __name__=='__main__': main()
