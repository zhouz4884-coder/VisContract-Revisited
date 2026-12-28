"""Scene text and object targets. Blind file selection before text; separate, symmetric input ablation after scoring."""
from pathlib import Path
from PIL import Image,ImageOps
import zipfile,io,math,hashlib,time,json,sys,torch
import engine4 as e,archive as ar,batch8 as bt,visual as v,low8
from engine4 import Model,Read,write,digest
def panel(stem):
    d=json.loads(Path(stem+'.json').read_bytes())
    with zipfile.ZipFile(stem+'.zip')as z:
        meta=json.loads(z.read('index.json'))
        for i,t in enumerate(d):
            r=meta[t['index']];a=z.read(str(r['id'])+'.jpg')
            assert t['sha']==r['sha']==hashlib.sha256(a).hexdigest()
            yield i,t['sha'],ImageOps.exif_transpose(Image.open(io.BytesIO(a))).convert('RGB'),t['qs']
def qfmt(m,q,ans=None,q2=None):
    fixed='\nAnswer the question using a single word or phrase.'
    msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q+fixed)])]
    if q2 is not None:
        msg+=[dict(role='assistant',content=ans),dict(role='user',content=[dict(type='text',text=q2+fixed)])]
    raw=m.proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
    t=m.tt(raw,add_special_tokens=False).input_ids
    assert t.count(m.marker)==1
    return t[t.index(m.marker)+1:]
def policies(m,im,sha,ref,three,two):
    p,x,b=v.capture(m,im,sha,'chart')
    div=v.plan.maxmin(v.plan.unitgram(x.cpu().numpy()));ix=torch.tensor(div,device='cuda')
    z,_=v.plan.layouts(m.rule,ref['policy']['measures'],p.n)
    lo,_=low8.schedules(m.rule,p.n,two,ref)
    blind=bt.neutral(p)
    for t in blind:t[p.idx]=-torch.inf
    acts=dict(full=(p.blocks,bt.neutral(p)),blind=(p.blocks,blind))
    for k in ('flat','cal','last'):acts[k]=bt.compressed(p,ix,z[k])
    acts['lowcal']=bt.compressed(p,ix,lo['cal']);memo={}
    for k in ('u33','credit','joint_rate'):acts['q'+k]=bt.quantized(p,three[k],memo)
    for k in ('u22','joint_rate','fisher'):acts[k]=bt.quantized(p,two[k],memo)
    acts['dup']=acts['qcredit']
    return p,b,bt.from_mask(p,list(acts.values())),list(acts)
def run_image(m,im,sha,qs,ref,three,two,ix):
    p,b,handle,names=policies(m,im,sha,ref,three,two)
    def trial(seqs):
        a,y=handle.answer_rows(seqs);pivot=names.index('qcredit')
        assert torch.equal(a[pivot],a[-1])and y[pivot]==y[-1]
        return dict(zip(names,y))
    first=qs[0]['q']
    f,idx,end=m.prepare(dict(image=im,source=sha,style='chart',prompt=first))
    assert end==p.end and torch.equal(f['input_ids'][0,:end],b['input_ids'][0,:end])
    suffix=f['input_ids'][0,end:].tolist();txt=qfmt(m,first)
    assert suffix[-len(txt):]==txt
    sep=suffix[:-len(txt)]
    result={'first':trial([suffix]*len(names))};seq=[suffix]
    if len(qs)>1:
        second=qs[1]['q'];r0=sep+qfmt(m,second)
        seq.append(r0)
        result['reset']=trial([r0]*len(names))
        answer=[sep+qfmt(m,first,result['first'][k]['text'],second)for k in names]
        result['own']=trial(answer)
    native=m.native(f)if ix%12==0 else None
    return dict(src=sha,index=ix,N=p.n,s=p.end-p.n,qids=[q['id']for q in qs],answers=result,native=native,duplicate=True),seq
def region(m,im,sha,box,suffixes):
    # Pixel-space diagnostic, never an input to the compressor. Exact target extent, no dilation.
    w,h=im.size
    x,y,r,b=box;assert 0<=x<r<=1 and 0<=y<b<=1
    rect=[int(x*w),int(y*h),math.ceil(r*w),math.ceil(b*h)]
    frame=im.copy();frame.paste((127,127,127),tuple(rect))
    p,_,blank=v.capture(m,frame,sha,'chart')
    control=bt.from_mask(p,[(p.blocks,bt.neutral(p))for _ in suffixes])
    z,y=control.answer_rows(suffixes)
    return dict(box=rect,answers=y,top=z.argmax(-1).tolist())
@torch.inference_mode()
def run(job,key):
    label=job[:-1];prefix={'Scene':'ocr','Object':'gqa','Viz':'viz'}[label]
    allpaths=[t for t in Path('.').glob(prefix+'*.zip')if t.stem[len(prefix):].isdecimal()]
    assert len(allpaths)==1
    stem=allpaths[0].stem;refs=Path(prefix+'_boxes.json')
    m=Model(key);ref,three=ar.price_env(key);two=ar.read_json('Low'+key+'/env.json')['fit']['layouts']
    d=Path(job);d.mkdir(exist_ok=False)
    deps=[stem+'.json',stem+'.zip','新任务判据.md','archive.py','low8.py','visual.py','engine4.py','batch8.py','quant.py']
    if label!='Viz':deps.append(refs.name)
    write(d/'env.json',dict(**m.env,script=digest(__file__),stem=stem,argv=sys.argv,dev=digest('Dev'+key+'/env.json'),
          low=digest('Low'+key+'/env.json'),inputs={k:digest(k)for k in deps}))
    st=time.time()
    for j,sha,im,qs in panel(stem):
        assert len(qs)==(1 if label=='Viz'else 2)
        r,seq=run_image(m,im,sha,qs,ref,three,two,j)
        if label!='Viz':
            entry=ar.read_json(refs)[j];assert entry['sha']==sha and len(entry['boxes'])==2
            aa,bb=entry['boxes']
            x1=region(m,im,sha,aa,seq);x2=region(m,im,sha,bb,seq)
            if aa==bb:assert x1==x2
            r.update(hideA=x1,hideB=x2)
        write(d/f'i{j:04d}.json',r)
        print(j+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j+1)
if __name__=='__main__':run(*sys.argv[1:])