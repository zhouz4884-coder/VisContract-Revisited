"""Gemma 4 E2B. Run build and read in separate processes from the R8 runtime directory."""
from pathlib import Path
from types import SimpleNamespace
import argparse, gc, hashlib, json, time, sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(HERE.parent))
import torch, transformers as tr
import engine4 as e, visual, dialog_io as dialog
from project_core import Projection,parse,project,joint_input,forward,greedy,verify_model,text_only,CODE_SHA
from engine4 import digest,write

def sha(b):return hashlib.sha256(b).hexdigest()
def tensor_sha(x):return sha(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
def tick():
    torch.cuda.synchronize()
    return time.perf_counter()
def before():
    tick();torch.cuda.reset_peak_memory_stats()
    m0=torch.cuda.memory_allocated()
    return m0,time.perf_counter()
def peak(m0):return int(torch.cuda.max_memory_allocated()-m0)
def report_env(m,a):
    return dict(tag='B',mode=a.mode,stem=a.stem,lo=a.lo,hi=a.hi,repeats=a.repeats,
        torch=str(torch.__version__),version=tr.__version__,device=torch.cuda.get_device_name(),
        source_hash=CODE_SHA,model=type(m.net).__name__,marker=m.marker,stop=m.ends,
        config=digest(Path('models')/m.rule['repo']/'config.json'),
        question_file=digest(a.stem+'.json'),argv=sys.argv,script=digest(__file__),
        core=digest(HERE/'project_core.py'),engine=digest(e.__file__),dialog=digest(dialog.__file__),
        visual=digest(visual.__file__),predictions=digest('predictions.json'))
def loaded_reader():
    r=e.metadata('B');p=Path('models')/r['repo']
    ref=Path('catalog')/(r['repo']+'.json')
    assert (p/'verified.manifest').read_text().strip()==digest(ref)
    for f,item in json.loads(ref.read_bytes())['files'].items():assert (p/f).stat().st_size==item['Size']
    proc=tr.AutoProcessor.from_pretrained(p,local_files_only=True,trust_remote_code=False)
    proc.image_processor.max_soft_tokens=280
    net=text_only(p)
    assert net.config.text_config.sliding_window==r['window']
    assert net.config.text_config.num_hidden_layers==r['n']
    assert net.config.text_config.num_kv_shared_layers==r['shared']
    stop=net.generation_config.eos_token_id
    m=SimpleNamespace(net=net,tt=proc.tokenizer,proc=proc,rule=r,marker=net.config.image_token_id,
                      ends=stop if isinstance(stop,list) else [stop if stop is not None else proc.tokenizer.eos_token_id])
    gc.collect();torch.cuda.empty_cache()
    return m
def render(m,ids,eos):
    # Mirror engine4.Model.answer, without inventing a terminal token.
    return dict(ids=ids,text=m.tt.decode(ids,skip_special_tokens=True).strip(),eos=eos)
def emit(m,im,path):
    # Image and fixed template only. Direct vision tower + connector. No question or language prefill.
    m0,t0=before()
    f,ix,end=m.prepare(dict(image=im,style='doc',prompt=''))
    s=end-len(ix)
    assert s>=0 and torch.equal(ix,torch.arange(s,end,device=ix.device))
    pre=f['input_ids'][0,:s].tolist()
    sep=dialog.bridge(m,f['input_ids'][0,end:].tolist(),'')
    t1=tick()
    x=project(m.net,f)
    assert tuple(x.shape)==(len(ix),m.net.config.text_config.hidden_size)
    t2=tick()
    pkt=Projection(pre,sep,m.marker,x)
    blob=pkt.blob()
    t3=tick()
    with path.open('xb')as stream:stream.write(blob)
    t4=tick()
    rec=dict(bytes=len(blob),sha=sha(blob),payload=x.numel()*x.element_size(),N=len(ix),D=x.size(1),
             before=len(pre),bridge=len(sep),prep_ms=(t1-t0)*1e3,vision_ms=(t2-t1)*1e3,
             pack_ms=(t3-t2)*1e3,write_ms=(t4-t3)*1e3,build_ms=(t4-t0)*1e3,peak=peak(m0))
    assert path.stat().st_size==rec['bytes'] and digest(path)==rec['sha']
    return rec
def native_compare(m,im,pkt,qs):
    # Cold, unmeasured alignment control. Compare on identical turns, also retain native own-history answers.
    checks=[];own=None;native_own=None
    for j,q in enumerate(qs):
        first=qs[0]['q'];second=q['q'] if j else None
        f,end=dialog.native(m,im,first,own,second)
        suffix=dialog.tokens(m,first,own,second)
        inputs=joint_input(m.net,pkt,suffix)
        assert end==len(pkt.before)+len(pkt.rows)
        assert torch.equal(inputs['input_ids'],f['input_ids']) and torch.equal(inputs['attention_mask'],f['attention_mask'])
        native_first=forward(m.net,f).logits[0,-1]
        native=m.native(f)
        ids,eos,first_z,_=greedy(m.net,inputs,m.ends,tick)
        y=render(m,ids,eos)
        baseline=native
        if j and native_own!=own:
            full_native,_=dialog.native(m,im,first,native_own,second)
            baseline=m.native(full_native)
        u=native_first.float().log_softmax(-1);v=first_z.float().log_softmax(-1)
        checks.append(dict(qid=q['id'],native=native,full_own=baseline,projected=y,
           same=(native==y),same_full_history=(baseline==y),native_first_sha=tensor_sha(native_first),
           first_sha=tensor_sha(first_z),first_equal=torch.equal(native_first,first_z),
           first_argmax=bool(native_first.argmax()==first_z.argmax()),
           max_abs=float((native_first.float()-first_z.float()).abs().max()),
           kl=float((u.exp()*(u-v)).sum().clamp_min(0)),input_len=inputs['input_ids'].size(1)))
        own=y['text'];native_own=baseline['text']
    return checks
@torch.inference_mode()
def build(a):
    m=e.Model('B');verify_model(m.net)
    path=Path(a.job);path.mkdir(exist_ok=False)
    env=report_env(m,a);env.update(images=digest(a.stem+'.zip'),original=m.env)
    write(path/'env.json',env)
    for i,src,im,qs in dialog.cases(a.stem,a.lo,a.hi):
        out=path/f'p{i:04d}.bin'
        data=emit(m,im,out)
        # Neither the diagnostics nor the Q1/Q2 prompts are used to produce the image blob.
        pkt=parse(out.read_bytes(),'cuda')
        if i==a.lo:
            p,x,blank=visual.capture(m,im,src,'doc')
            assert torch.equal(pkt.rows,x.to(dtype=e.DT))
            assert pkt.before==blank['input_ids'][0,:p.end-p.n].tolist()
            del p,x,blank
        checks=native_compare(m,im,pkt,qs)
        row=dict(index=i,src=src,qids=[q['id'] for q in qs],checks=checks,**data)
        write(path/f'i{i:04d}.json',row)
        print('build',i,data['bytes'],[q['same']for q in checks],[q['first_equal']for q in checks],flush=True)
        del pkt
    print('completed',a.job,a.hi-a.lo,flush=True)

def timing(m,image_file,qs):
    own=None;stats=[];identity=None
    for j,q in enumerate(qs):
        t=time.perf_counter()
        suffix=dialog.tokens(m,qs[0]['q'],own,q['q'] if j else None)
        prompt_ms=1000*(time.perf_counter()-t)
        m0,t0=before()
        blob=image_file.read_bytes()
        t1=time.perf_counter()
        pkt=parse(blob,'cuda')
        inputs=joint_input(m.net,pkt,suffix)
        ids,eos,first_z,t2=greedy(m.net,inputs,m.ends,tick)
        y=render(m,ids,eos)
        t3=tick()
        pk=peak(m0)
        identity1=len(blob),sha(blob)
        if identity is None:identity=identity1
        else:assert identity1==identity
        stats.append(dict(qid=q['id'],y=y,prompt_ms=prompt_ms,disk_ms=(t1-t0)*1e3,first_ms=(t2-t0)*1e3,
              total_ms=(t3-t0)*1e3,gpu_first_ms=(t2-t1)*1e3,gpu_total_ms=(t3-t1)*1e3,
              peak=pk,resident=m0,steps=len(ids)+int(eos),suffix=len(pkt.bridge)+len(suffix),
              length=inputs['input_ids'].size(1),first_sha=tensor_sha(first_z)))
        own=y['text']
        del inputs,pkt,blob,first_z
    return stats,identity
@torch.inference_mode()
def read(a):
    m=loaded_reader()
    env=report_env(m,a)
    env.update(vision=False,audio=False,reader_parameters=sum(x.numel()for x in m.net.parameters()),
               persistent_cuda=int(torch.cuda.memory_allocated()),source_dir=a.source,warmup=1)
    path=Path(a.job);path.mkdir(exist_ok=False)
    write(path/'env.json',env)
    rows=json.loads(Path(a.stem+'.json').read_bytes())
    assert a.hi<=len(rows)
    for i in range(a.lo,a.hi):
        r=rows[i];assert r['index']==i and len(r['qs'])==2
        file=Path(a.source)/f'p{i:04d}.bin'
        if i==a.lo:timing(m,file,r['qs'])
        trials=[];ident=None
        for rep in range(a.repeats):
            u,new_id=timing(m,file,r['qs'])
            if ident is None:ident=new_id
            else:
                assert ident==new_id
                assert all(v['y']==w['y'] and v['first_sha']==w['first_sha'] for v,w in zip(trials[0],u))
            trials.append(u)
        write(path/f'i{i:04d}.json',dict(index=i,src=r['sha'],qids=[q['id'] for q in r['qs']],
                   bytes=ident[0],sha=ident[1],trials=trials))
        print('read',i,ident[0],[round(v['first_ms'],3)for v in trials[-1]],flush=True)
    print('completed',a.job,a.hi-a.lo,flush=True)
def compare(a):
    # Offline audit only. This command may use the writer controls, unlike read().
    left=Path(a.source);right=Path(a.job)
    b,c=[json.loads((d/'env.json').read_bytes()) for d in (left,right)]
    for h in ('tag','stem','version','source_hash','config','script','core','engine','dialog','visual','predictions','marker','stop','question_file'):
        assert b[h]==c[h],h
    assert b['mode']=='build'and c['mode']=='read'and not c['vision']
    assert b['lo']<=c['lo'] and c['hi']<=b['hi']
    total=0;counts=[0]*5
    for j in range(c['lo'],c['hi']):
        w,r=[json.loads((p/f'i{j:04d}.json').read_bytes())for p in (left,right)]
        assert all(w[k]==r[k]for k in ('index','src','qids','bytes','sha'))
        for q1,q2 in zip(w['checks'],r['trials'][0],strict=True):
            assert q1['qid']==q2['qid'] and q1['input_len']==q2['length']
            counts[0]+=q1['first_equal'];counts[1]+=q1['same'];counts[2]+=q1['first_sha']==q2['first_sha']
            counts[3]+=q1['projected']==q2['y'];counts[4]+=q1['full_own']==q2['y'];total+=1
    print(dict(turns=total,within_full_logits=counts[0],within_full_seq=counts[1],reader_logits=counts[2],
               reader_sequence=counts[3],reader_vs_native_own=counts[4]),flush=True)
    assert counts[2]==counts[3]==total,'different projected path after reloading'
    assert counts[0]==counts[1]==counts[4]==total,'inspect native divergence'
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['build','read','compare']);ap.add_argument('job')
    ap.add_argument('--source',default='PJBuildB')
    ap.add_argument('--stem',default='dialog96',choices=['dialog96','cal12'])
    ap.add_argument('--lo',type=int,default=0);ap.add_argument('--hi',type=int)
    ap.add_argument('--repeats',type=int,default=2)
    args=ap.parse_args()
    if args.hi is None:args.hi=12 if args.stem=='cal12' else 24
    assert 0<=args.lo<args.hi<=(12 if args.stem=='cal12'else 96) and args.repeats>0
    if args.mode!='compare':assert torch.cuda.device_count()==1,'select one visible GPU'
    dict(build=build,read=read,compare=compare)[args.mode](args)
if __name__=='__main__':main()

