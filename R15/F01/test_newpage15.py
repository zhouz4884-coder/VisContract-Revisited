"""R15 adapter self-check with artificial PNGs and tensors. No model or data inputs."""
import hashlib, importlib.util, io, json, os, sys, tempfile, unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace as Obj
from unittest.mock import patch
if os.name=='nt':
    os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
from PIL import Image
import torch
import newpage15 as adapter

ROOT=Path(__file__).resolve().parents[2]
def digest(b):
    return hashlib.sha256(b).hexdigest()
def load(name,rel):
    spec=importlib.util.spec_from_file_location(name,ROOT/rel)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def numeric():
    base=ModuleType('base10')
    guard=ModuleType('guard12')
    guard.H=base.H=digest
    bits=load('bits','R8/bits.py')
    with patch.dict(sys.modules,base10=base,bits=bits,guard12=guard,external12=ModuleType('external12')):
        codec=load('codec10','R10/codec10.py')
        with patch.dict(sys.modules,codec10=codec):
            pack=load('pack12','R12/F01/pack12.py')
    return codec,pack

def synth(tmp):
    x=io.BytesIO()
    Image.new('RGB',(20,30),(0,50,128)).save(x,'PNG')
    png=x.getvalue()
    data=json.dumps(dict(j=0,sha=digest(png),questions=['a?','b?'])).encode()
    (tmp/'i000.png').write_bytes(png)
    (tmp/'i000.json').write_bytes(data)
    row=dict(j=0,sha=digest(png),packet=digest(data),source=digest(b'artificial'),size=[20,30])
    return {'rows':[row]+[None]*95}

def synthetic_page():
    G=torch.Generator().manual_seed(152)
    dims=[128,256,512]
    h,n,s=2,7,4
    rule=dict(heads=h,price=[4*h*d for d in dims],owner=[0,1,2,2],sources={'global':[2]})
    kv=[tuple(torch.randn(1,h,s+n,d,generator=G).bfloat16() for _ in range(2))for d in dims]
    return Obj(model=Obj(rule=rule),N=n,start=s+n,s=s,delta=-1,full=kv)
class Adapter(unittest.TestCase):
    def test_binding(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()
            manifest=synth(root)
            row=adapter._entry(manifest,0)
            self.assertEqual(adapter._questions(row,root),['a?','b?'])
            with adapter._image(row,root)as image:self.assertEqual(image.size,(20,30))
            for i in (-1,96,1.0,True):
                with self.assertRaises(ValueError):adapter._entry(manifest,i)
            with self.assertRaises(ValueError):adapter._entry({'rows':[row]},0)
            with self.assertRaises(ValueError):adapter._image(dict(row,size=[30,20]),root)
            with self.assertRaises(ValueError):adapter._image(dict(row,sha='0'*64),root)
            with self.assertRaises(ValueError):adapter._questions(dict(row,packet='0'*64),root)
            packet=json.loads((root/'i000.json').read_bytes())
            packet['answer']='forbidden'
            buf=json.dumps(packet).encode()
            (root/'i000.json').write_bytes(buf)
            with self.assertRaises(ValueError):adapter._questions(dict(row,packet=digest(buf)),root)
    def test_frozen_codec(self):
        codec,pack=numeric()
        p=synthetic_page()
        with patch.dict(sys.modules,codec10=codec,pack12=pack):
            sh=adapter._encode(p)
        self.assertEqual(sh.meta['layout'],[[1,2]]*3)
        self.assertEqual(sh.meta['sha'],digest(sh.raw))
        self.assertEqual(len(sh.raw),sh.meta['bytes'])
        g=p.model.rule['sources']['global']
        gg=sh.blocks((g,g),[1.75,1.25])
        gl=sh.blocks(((),g),[1.,1.25])
        self.assertTrue(all(b[1] is c[1] for b,c in zip(gg,gl)))
        self.assertTrue(torch.equal(gl[2][0][:,:,:p.s],p.full[2][0][:,:,:p.s]))
        self.assertFalse(torch.equal(gg[2][0][:,:,p.s:],gl[2][0][:,:,p.s:]))
    def test_prefix_before_prompt(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()
            manifest=synth(root)
            timeline=[]
            p=synthetic_page()
            codec,pack=numeric()
            def capture(m,image,sha):
                timeline.append('capture')
                self.assertFalse(hasattr(p,'qs'))
                return p,None
            def bind(p,image,blank,q):
                self.assertEqual(q,['a?','b?'])
                timeline.append('bind')
            read=adapter._read
            encode=adapter._encode
            def tracked_read(dir,j,ext,sha):
                timeline.append(ext)
                return read(dir,j,ext,sha)
            def tracked_encode(x):
                a=encode(x)
                timeline.append('encoded')
                return a
            with patch.dict(sys.modules,codec10=codec,pack12=pack),patch.multiple(adapter,
                    _READY=root,_validate_rule=lambda m:None,_capture=capture,
                    _encode=tracked_encode,_read=tracked_read,_bind=bind):
                adapter.build(p.model,0,manifest)
            self.assertEqual(timeline,['png','capture','encoded','json','bind'])
if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
