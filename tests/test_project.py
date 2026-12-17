"""只使用临时目录、内存图片、原始空白报告模板。"""
import sys, unittest, tempfile, argparse, io, zipfile, json, math, importlib.util
from collections import Counter
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from PIL import Image
from docx import Document
from utils import *
import fusion, metrics, prepare_data as prep, evaluate, build_report as report
import validate_submission as sub, validate_report as vr, infer_flir as flir, summary, predict
from visuals import SCENES

class Core(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        arg=argparse.Namespace(config='configs/default.yaml',set=['paths.output='+str(self.root/'out'),'paths.docs='+str(self.root/'docs')],final=False,repair_reason='')
        self.cfg=Config(arg)
    def test_wbf(self):
        a=[[0,.1,.1,.5,.6,.9]]
        b=[[1,.1,.1,.5,.6,.9]]
        self.assertEqual(len(fusion.wbf([a,b],[.5,.5],.5)),2)
        self.assertEqual(fusion.wbf([[],[]],[.5,.5],.5),[])
        b[0][0]=0
        b[0][1]=.15
        merged=fusion.wbf([a,b],[.7,.3],.5)
        self.assertEqual(len(merged),1)
        self.assertAlmostEqual(merged[0][1],.115)
        self.assertAlmostEqual(merged[0][-1],.9)
        pred=[[0,100,15,1199,520,.8],[1,12,30,152,441,.55]]
        np.testing.assert_allclose(fusion.fuse_pair(pred,pred,1200,520,self.cfg.classes,dict(A=.3,B=.7,iou=.5)),pred)
        self.assertEqual(xyxy(xywh(pred[0][1:5])),pred[0][1:5])
    def test_halves(self):
        grid=[dict(halves=[.9,.5],mean=.7),dict(halves=[.65,.61],mean=.63)]
        self.assertIs(evaluate.choose_v2(grid,[.5,.5]),grid[1])
        self.assertIsNone(evaluate.choose_v2(grid,[.7,.5]))
    def test_split(self):
        labels=np.random.default_rng(99).integers(0,2,(4200,6)).tolist()
        for row in labels[:10]: row[:]=[0]*6
        a=prep.stratify(labels,[2940,630,630],42)
        self.assertEqual([len(x) for x in a],[2940,630,630])
        self.assertEqual(sorted(sum(a,[])),list(range(4200)))
        self.assertEqual(a,prep.stratify(labels,[2940,630,630],42))
    def test_voc(self):
        xml='<annotation><filename>wrong.png</filename>'
        for x in [-3,1,2]:
            xml+=f'<object><name>People</name><difficult>1</difficult><bndbox><xmin>{x}</xmin><ymin>2</ymin><xmax>2</xmax><ymax>9</ymax></bndbox></object>'
        counts=Counter()
        ans=prep.parse(xml+'</annotation>','z',self.cfg.names,5,8,counts,Counter())
        self.assertEqual(ans,[[0,0,2,2,8],[0,1,2,2,8]])
        self.assertEqual((counts['difficult'],counts['discarded'],counts['filename_mismatch']),(3,1,1))
    def test_pr(self):
        boxes=[[i,i*20,0,i*20+10,10] for i in range(6)]
        rows=[dict(id=7,boxes=boxes,stem='q')]
        raw={7:[[*r,.7] for r in boxes]+[[*boxes[0],.6]]}
        a=metrics.pr(rows,raw,self.cfg.names)
        self.assertEqual((a['threshold'],a['P'],a['R']),(.7,1.,1.))
        b=metrics.pr(rows,raw,self.cfg.names,.5)
        self.assertEqual(b['errors']['People']['fp'],1)
        self.assertEqual(metrics.pr(rows,{7:[]},self.cfg.names)['R'],0)
        self.assertEqual(metrics.diagnose(rows,raw,.5)[1][0]['fp'],1)
    def test_boot(self):
        gt=np.array([1,1])
        ids=np.array([0,0,1])
        hits=np.array([[False,True,True]]*10)
        data=[(gt,ids,hits,[])]
        self.assertAlmostEqual(metrics.boot_ap(data,np.ones(2,int)),2/3)
        self.assertAlmostEqual(metrics.boot_ap(data,np.array([0,2])),1.)
        tied=[(gt,ids,hits,[(0,2)])]
        self.assertAlmostEqual(metrics.boot_ap(tied,np.array([2,0])),.5)
        ci=metrics.bootstrap(data,data,2/3,2/3,2,1000,42)
        self.assertEqual(ci['ci95'],[0.,0.])
    @unittest.skipUnless(importlib.util.find_spec('pycocotools'),'本地安装 pycocotools 后自动运行')
    def test_cocoeval_real_api(self):
        rows=[dict(id=i,width=500,height=300) for i in [1,2]]
        gt=dict(images=rows,categories=[dict(id=i+1,name=n) for i,n in enumerate(self.cfg.names)],annotations=[
             dict(id=6*j+k+1,image_id=j+1,category_id=k+1,bbox=[1,2,10,10],iscrowd=0,area=100) for j in range(2) for k in range(6)])
        for hit in [True,False]:
            pred={i:[[k,1,2,11,12,.9] for k in range(6)] if hit else [] for i in [1,2]}
            m,b=metrics.coco(gt,rows,pred,self.cfg.names,keep=True)
            self.assertAlmostEqual(m['map'],float(hit))
            self.assertAlmostEqual(metrics.boot_ap(b,np.ones(2,int)),m['map'])
    def test_submission(self):
        cfg=self.cfg
        infos={k:{3:(100,200,'path')} for k in cfg.c['splits']}
        r=dict(image_id=3,category_id=1,bbox=[1.,2.,50.,25.],score=.4)
        for bad in (dict(image_id=7),dict(category_id=2),dict(score=1.5),dict(score=float('nan')),dict(file_name='bad'),dict(bbox=[55.,20.,60.,17.]),dict(bbox=[1.,0.,0.,5.]),dict(image_id=True)):
            with self.assertRaises(ValueError): sub.check([{**r,**bad}],infos['images_rgb_val'],cfg.ids)
        for bad in ([r]*101,[r,{**r,'score':.5}]):
            with self.assertRaises(ValueError): sub.check(bad,infos['images_rgb_val'],cfg.ids)
        for raw in (b'{}',b'\xef\xbb\xbf[]'):
            with self.assertRaises(ValueError): list(sub.entries(io.BytesIO(raw)))
        for extra in [False,True]:
            with zipfile.ZipFile(cfg.zip,'w') as z:
                for k in infos: z.writestr(k+'.json',json.dumps([r]))
                z.writestr('README.txt','ok')
                if extra: z.writestr('sub/file','no')
            if extra:
                with self.assertRaises(ValueError): sub.validate(cfg.zip,infos,cfg.ids)
            else: self.assertEqual(len(sub.validate(cfg.zip,infos,cfg.ids)),4)
        records=list(flir.records(3,[[k,-5,10,500,50,.5] for k in range(6)]*110,cfg.ids,100,200))
        self.assertEqual(len(records),600)
        self.assertEqual(records[0]['bbox'],[0.,10.,100.,40.])
    def test_flir_resume(self):
        cfg=self.cfg
        pic=io.BytesIO()
        Image.new('L',(50,60),43).save(pic,'PNG')
        zpath=self.root/'mini.zip'
        with zipfile.ZipFile(zpath,'w') as z:
            for key in cfg.c['splits']:
                cfg.c['splits'][key]=1
                p='nested/'+key+'/'
                z.writestr(p+'image_info.json',json.dumps(dict(images=[dict(id=0,width=50,height=60,file_name='data/img.png')])))
                z.writestr(p+'data/img.png',pic.getvalue())
        def fake(im):
            self.assertEqual(im.shape,(60,50,3))
            return [[0,1,1,35,35,.2],[1,0,9,33,52,.6]]
        with zipfile.ZipFile(zpath) as z:
            infos=sub.inventory(cfg,z)
            for split,db in infos.items():
                p,seen=flir.process(cfg,z,split,db,fake,'cache')
                flir.process(cfg,z,split,db,None,'cache')
                self.assertEqual(seen,[0])
                self.assertEqual([r['score'] for r in read(p)],[.6,.2])
    def test_report_empty(self):
        d=report.empty(self.cfg)
        vr.validate_doc(d,self.cfg)
        with self.assertRaises(ValueError): vr.validate_doc(d,self.cfg,final=True)
        d.tables[6].cell(1,1).text='[ 填写 ]'
        with self.assertRaises(ValueError): vr.validate_doc(d,self.cfg)
        d.add_table(1,1)
        with self.assertRaises(ValueError): report.shape(d)
    def test_synthetic_pipeline(self):
        cfg=self.cfg
        cfg.c.update(sizes=[6,3,3],expected=[12]*6,smoke_size=3)
        cfg.paths['m3fd']=self.root/'synthetic.zip'
        with zipfile.ZipFile(cfg.paths['m3fd'],'w') as z:
            for i in range(12):
                buf=io.BytesIO()
                Image.new('RGB',(360,240),(i,i,i)).save(buf,'PNG')
                for folder in ('Vis','Ir'): z.writestr(f'mini/{folder}/{i:03}.png',buf.getvalue())
                objs=''.join(f'<object><name>{n}</name><bndbox><xmin>{j*50+1}</xmin><ymin>1</ymin><xmax>{j*50+30}</xmax><ymax>80</ymax></bndbox></object>' for j,n in enumerate(cfg.names))
                z.writestr(f'mini/Annotation/{i:03}.xml','<annotation>'+objs+'</annotation>')
        prep.run(cfg)
        prep.run(cfg)
        self.assertEqual(len(cfg.rows('test')),3)
        self.assertTrue(set(read(cfg.data/'split.json')['val']).isdisjoint(read(cfg.data/'split.json')['test']))
        self.assertNotIn('test',yaml.safe_load((cfg.data/'RGB/data.yaml').read_text()))
        rows=cfg.rows('test')
        write(cfg.choice,{k:dict(stem=r['stem'],confirmed=True,substitute=j==2) for j,(k,r) in enumerate(zip(SCENES,rows))})
        pred={r['id']:[[0,1.,1.,30.,80.,.8]] for r in rows}
        write(cfg.results/'test_predictions.json',{m:pred for m in MODELS})
        cm,fail=metrics.diagnose(rows,pred,.5)
        v=dict(map=.15,map50=.2,ap=dict.fromkeys(cfg.names,.15),ap50=dict.fromkeys(cfg.names,.2),size=dict(small=None,medium=.15,large=None),
          pr50=[.2]*101,params=123456,gflops=23.,fps=40.,confusion=cm,failures=fail,**metrics.pr(rows,pred,cfg.names,.5))
        models={m:v for m in MODELS}
        params=dict(V1=dict(ir=.5,iou=.55),V2=dict(A=.5,B=.5,iou=.55))
        env=dict(gpu='Fixture',cpu='Synthetic',ram_GiB=1,python='3.12',cuda='fixture',versions={'torch':'fixture','ultralytics':'fixture'})
        sel=dict(negative=True,params=params,baseline_halves=[.15,.15],V1=[dict(params=params['V1'],map=.15,map50=.2)]*9,
            V2=[dict(params=params['V2'],halves=[.15,.15],mean=.15,passes=False)]*9)
        va=dict(selection=sel,models=models,environment=env,n=3)
        te=dict(models=models,bootstrap=dict(n=1000,seed=42,delta=0.,ci95=[0.,0.]),n=3)
        write(cfg.results/'metrics_val.json',va)
        write(cfg.results/'metrics_test.json',te)
        t=dict(signature=cfg.signature,split=cfg.split_hash(),options=dict(model='fixture',epochs=2,batch=2,workers=0,imgsz=640),requested=cfg.c['train'],environment=env,history=[])
        for b in BRANCH:
            write(cfg.weights/b/'results.csv','epoch,train/box_loss,train/cls_loss,train/dfl_loss,metrics/mAP50-95(B)\n1,1,1,1,0.1\n2,.5,.5,.5,.15\n')
            write(cfg.weight(b),'fixture')
            t[b]=dict(first=dict(optimizer='Test',initial_lr=[.01],amp=True),sha256=sha(cfg.weight(b)),epochs_run=2,peak_GiB=1.,median_s=3.,best_val_map_epoch=2)
        write(cfg.weights_info,t)
        f=dict(training=t,params=params,negative=True,predict=cfg.c['predict'],fusion=cfg.c['fusion'],bootstrap=1000,val_sha=sha(cfg.results/'metrics_val.json'),data_sha={})
        f['thresholds']={m:models[m]['threshold'] for m in MODELS}
        write(cfg.freeze,f)
        write(cfg.lock,dict(status='complete',finished=now(),freeze_sha=sha(cfg.freeze),artifacts={'metrics_test.json':sha(cfg.results/'metrics_test.json')}))
        write(cfg.analysis,{k:'合成单测，禁止作为实测。' for k in report.KEYS})
        cfg.a.final=True
        d=report.build(cfg)
        d.save(cfg.doc)
        d=Document(cfg.doc)
        vr.validate_doc(d,cfg,te,va,t,True)
        summary.run(cfg)
        self.assertLessEqual(len((cfg.results/'METRICS_FOR_CHAT.md').read_text().splitlines()),150)
        d.tables[6].cell(1,2).text='0.9876'
        with self.assertRaises(ValueError): vr.validate_doc(d,cfg,te,va,t,True)
        write(cfg.weight('RGB'),'changed')
        with self.assertRaises(ValueError): cfg.complete()
    def test_synchronized_fallback(self):
        import train_branches as train
        cfg=self.cfg
        init=self.root/'n.pt'
        init.write_bytes(b'test')
        p=dict(options=dict(batch=8,epochs=100,workers=4,imgsz=640,model='yolov8s'),history=[])
        with patch.object(train,'initial',return_value=init):
            for expected in (4,2):
                train.change(cfg,p,'oom')
                self.assertEqual(p['options']['batch'],expected)
            train.change(cfg,p,'oom')
            self.assertEqual(p['options']['model'],'yolov8n')
            for expected in (2,0):
                train.change(cfg,p,'workers')
                self.assertEqual(p['options']['workers'],expected)
            p['options']['model']='yolov8s'
            for key,val in [('epochs',50),('model','yolov8n'),('imgsz',512)]:
                train.change(cfg,p,'time')
                self.assertEqual(p['options'][key],val)
        self.assertEqual(read(cfg.plan),p)
    def test_empty_prediction_and_sort(self):
        self.assertEqual(list(flir.records(0,[],self.cfg.ids,100,100)),[])
        self.assertEqual(sub.check([], {0:(100,100,'')}, self.cfg.ids)['empty_images'],1)
        self.assertEqual(fusion.fuse_pair([],[],100,100,self.cfg.classes,dict(A=.5,B=.7,iou=.5)),[])
    def test_eval_lock(self):
        cfg=self.cfg
        write(cfg.lock,dict(status='complete'))
        with patch.object(cfg,'frozen',return_value={}),patch.object(cfg,'complete') as ready,patch.object(evaluate,'verify') as cuda:
            evaluate.evaluate(cfg)
            ready.assert_called_once()
            cuda.assert_not_called()
        cfg.lock.unlink()
        with patch.object(cfg,'frozen',return_value={}),patch.object(evaluate,'verify'),patch.object(evaluate,'env',return_value={}),patch.object(cfg,'split_hash',return_value='fixtures'):
            write(cfg.freeze,'fixture')
            with self.assertRaises(FileNotFoundError): evaluate.evaluate(cfg)
            self.assertEqual(read(cfg.lock)['status'],'failed')
            with self.assertRaises(ValueError): evaluate.evaluate(cfg)
            cfg.a.repair_reason='程序缺少路径读入保护'
            with self.assertRaises(FileNotFoundError): evaluate.evaluate(cfg)
            self.assertEqual(len(list((cfg.results/'repairs').glob('*/test_eval_manifest.json'))),1)
    def test_val_grid_connections(self):
        cfg=self.cfg
        rows=[dict(id=i,width=80,height=80) for i in range(10)]
        write(cfg.data/'val.json',{})
        pred={i:[[k,1,2,16,19,.8] for k in range(6)] for i in range(10)}
        raw={'IR':pred,'RGB':pred}
        with patch.object(evaluate,'coco',return_value=dict(map=.4,map50=.55)) as calls:
            sel=evaluate.select(cfg,rows,raw)
        self.assertTrue(sel['negative'])
        self.assertIs(raw['V1'],raw['V2'])
        self.assertEqual(calls.call_count,9+2+18)
        a,b=sel['half_ids']
        self.assertEqual(len(a),len(b))
        self.assertEqual(len(set(a+b)),10)
        self.assertEqual(len(sel['V2']),9)
if __name__=='__main__': unittest.main()
