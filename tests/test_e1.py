"""E1 最小回归，仅用临时文件，禁止访问真实训练集或运行模型。"""
import argparse,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from docx import Document
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from utils import Config,BRANCH,MODELS,write,sha,training_records
import predict,prepare_data,train_branches,validate_submission as sub,summary
import validate_report as vr
from visuals import SCENES

class E1(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.cfg=Config(argparse.Namespace(config='configs/default.yaml',final=False,repair_reason='',
            set=['paths.output='+str(self.root/'out'),'paths.docs='+str(self.root/'docs')]))
    def test_01_export(self):
        data=self.cfg.data
        spec={'train':['1'],'val':['2'],'test':['3']}
        write(data/'split.json',spec)
        write(data/'split.sha256',sha(data/'split.json'))
        for key,items in spec.items():
            for b in BRANCH:
                for folder,ext in [('images','.png'),('labels','.txt')]:
                    write(data/b/folder/key/(items[0]+ext),'')
        self.assertEqual(prepare_data.verify_export(data),3)
        extra=data/'IR/images/train/3.JPG'
        write(extra,'')
        with self.assertRaises(ValueError): prepare_data.verify_export(data)
        extra.unlink()
        (data/'RGB/labels/test/3.txt').unlink()
        with self.assertRaises(ValueError): prepare_data.verify_export(data)
    def test_02_fps(self):
        with patch.object(predict,'_measure',side_effect=lambda *a:{m:{'fps':i,'ms':[i]} for i,m in enumerate(a[-1])}) as fn:
            neg=predict.benchmark(None,None,None,None,None,negative=True)
            self.assertEqual(fn.call_args.args[-1],('RGB','IR','V1'))
            self.assertEqual(neg['V2'],dict(neg['V1'],reused_from='V1'))
            pos=predict.benchmark(None,None,None,None,None)
            self.assertNotEqual(pos['V1']['fps'],pos['V2']['fps'])
    def test_03_freeze(self):
        c=self.cfg
        params={'V1':{'ir':.5},'V2':{'A':.3,'B':.7}}
        write(c.results/'metrics_val.json',dict(selection=dict(params=params,negative=False),
              models={k:dict(threshold=.45) for k in MODELS}))
        f=dict(training={},predict=c.c['predict'],fusion=c.c['fusion'],bootstrap=c.c['bootstrap'],
            val_sha=sha(c.results/'metrics_val.json'),params=params,negative=False,
            thresholds=dict.fromkeys(MODELS,.45),data_sha={})
        with patch.object(c,'trained',return_value={}):
            write(c.freeze,f)
            self.assertEqual(c.frozen(),f)
            for bad in (dict(params={}),dict(negative=True),dict(thresholds=dict.fromkeys(MODELS,.2))):
                write(c.freeze,{**f,**bad})
                with self.assertRaises(ValueError): c.frozen()
    def test_04_history(self):
        p=self.root
        def csv(data): write(p/'results.csv','epoch,metrics/mAP50-95(B)\n'+data)
        write(p/'epochs.json',{str(k):dict(seconds=1.,peak_GiB=2.) for k in (1,2)})
        csv('1,.3\n2,.4\n')
        training_records(p,100,dict(epochs_run=2,best_val_map_epoch=2))
        with self.assertRaises(ValueError): training_records(p,1)
        for data in ('1,.3\n1,.4\n','1,.3\n3,.4\n','1,.3\n2,nan\n','1,.3\n'):
            csv(data)
            with self.assertRaises(ValueError): training_records(p,100)
    def test_04_recovery(self):
        p=self.root
        rec=train_branches.recovery
        self.assertEqual(rec(p,False,False),'new')
        self.assertEqual(rec(p,True,True),'resume')
        for f in ('job.json','weights/last.pt','weights/best.pt','epochs.json','results.csv'): write(p/f,'fixture')
        with self.assertRaises(ValueError): rec(p,True,False)
        write(p/'train_returned.json',train_branches.returned_files(p))
        self.assertEqual(rec(p,True,False),'finish')
        write(p/'weights/best.pt','bad')
        with self.assertRaises(ValueError): rec(p,True,False)
    def test_05_cache(self):
        c=self.cfg
        c.paths['flir']=self.root/'blind.zip'
        write(c.freeze,'fixture')
        write(c.paths['flir'],'first')
        original=sub.provenance(c)
        with patch.object(sub,'sha',side_effect=lambda p:'new' if p.name=='predict.py' else sha(p)):
            self.assertNotEqual(sub.provenance(c)['signature'],original['signature'])
        write(c.paths['flir'],'second')
        self.assertNotEqual(sub.provenance(c)['signature'],original['signature'])
        write(c.results/'flir_run.json',original)
        with patch.object(c,'frozen',return_value={}):
            with self.assertRaisesRegex(ValueError,'缓存签名'): sub.run(c)
    def test_08_summary(self):
        c=self.cfg
        file=c.results/'metrics_test.json'
        write(file,dict(n=31,models={m:dict(map=.4321) for m in MODELS}))
        write(c.results/'failure_cases.json',[dict(stem='OLDCASE')])
        def output():
            summary.run(c)
            return (c.results/'METRICS_FOR_CHAT.md').read_text()
        for status in ('failed','running','complete'):
            write(c.lock,dict(status=status,artifacts={'metrics_test.json':'bad'},freeze_sha=sha(file)))
            with patch.object(c,'frozen',return_value={}):
                text=output()
                self.assertNotIn('test RGB',text)
                self.assertNotIn('OLDCASE',text)
        write(c.lock,dict(status='complete',artifacts={'metrics_test.json':sha(file)}))
        with patch.object(c,'frozen',return_value={}): self.assertIn('test RGB',output())
    def test_09_pdf(self):
        c=self.cfg
        Document().save(c.doc)
        pdf=c.doc.with_suffix('.pdf')
        pdf.write_bytes(b'%PDF-'+b'x'*600)
        write(c.results/'figure_manifest.json',vr.report_receipt(c,c.doc,pdf))
        vr.verify_receipt(c)
        pdf.write_bytes(b'%PDF-'+b'y'*600)
        with self.assertRaises(ValueError): vr.verify_receipt(c)
    def test_10_figures(self):
        c=self.cfg
        d=Document()
        write(c.lock,dict(status='complete'))
        write(c.choice,{k:dict(confirmed=True,stem=None) for k in SCENES})
        write(c.results/'failure_cases.json',[])
        for i,name in enumerate('architecture ablation baseline ap cost errors training pr confusion'.split()):
            path=c.figures/(name+'.png')
            Image.new('RGB',(5,5),(35,i,230)).save(path)
            d.add_picture(str(path))
        d.save(c.doc)
        pdf=c.doc.with_suffix('.pdf')
        pdf.write_bytes(b'%PDF-'+b'x'*600)
        write(c.results/'metrics_test.json',{'n':1})
        write(c.results/'figure_manifest.json',vr.report_receipt(c,c.doc,pdf))
        vr.verify_receipt(c)
        write(c.results/'metrics_test.json',{'n':2})
        with self.assertRaises(ValueError): vr.verify_receipt(c)
        write(c.results/'metrics_test.json',{'n':1})
        write(c.figures/'pr.png','changed')
        with self.assertRaisesRegex(ValueError,'嵌入'): vr.verify_receipt(c)
if __name__=='__main__': unittest.main()
