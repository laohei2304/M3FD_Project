import os,fcntl,sys,traceback
from utils import *
import summary

STAGES=('prepare','smoke','train','fuse','eval','flir','report','validate')
class Tee:
    def __init__(self,old,log): self.old=old; self.log=log
    def write(self,s):
        self.old.write(s)
        self.log.write(s)
        self.log.flush()
        return len(s)
    def flush(self): self.old.flush(); self.log.flush()
    def __getattr__(self,n): return getattr(self.old,n)

def main():
    a=args(lambda p:p.add_argument('--stage',required=True,choices=(*STAGES,'all')))
    cfg=Config(a)
    lock=(cfg.logs/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    log=(cfg.logs/(a.stage+'.log')).open('a',encoding='utf8')
    sys.stdout=Tee(sys.stdout,log)
    sys.stderr=Tee(sys.stderr,log)
    require(not a.repair_reason or a.stage=='eval','--repair-reason 仅配合 eval')
    write(cfg.logs/'effective.yaml',yaml.safe_dump(cfg.c,allow_unicode=True))
    import prepare_data,train_branches,evaluate,infer_flir,validate_submission,build_report,validate_report
    def validate():
        cfg.complete()
        validate_submission.run(cfg)
        validate_report.run(cfg)
    functions=[prepare_data.run,lambda c:train_branches.run(c,True),train_branches.run,evaluate.fuse,evaluate.evaluate,infer_flir.run,build_report.run,lambda c:validate()]
    for stage,fn in zip(STAGES,functions):
        if a.stage not in ('all',stage): continue
        print('\n',now(),stage)
        if stage in ('report','flir'):
            marker='report_validation.json' if stage=='report' else 'submission_validation.json'
            (cfg.results/marker).unlink(missing_ok=True)
        try:
            fn(cfg)
            summary.run(cfg)
        except BaseException as e:
            traceback.print_exc()
            summary.run(cfg,str(e))
            raise
    print('回传摘要',cfg.results/'METRICS_FOR_CHAT.md')
if __name__=='__main__': main()
