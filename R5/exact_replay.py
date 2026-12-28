"""Use exactly the native decoding call and stored replay call. Leave the BF16 loader's FP32 buffers untouched."""
import sys,time,os,json,torch
from pathlib import Path
import replay_audit as old
from replay_audit import p,ad,b,t,sha,write,targets
def inputs(net,proc,item,dt):
    from PIL import Image
    import zipfile,hashlib,io
    file,prompts,style=p.SOURCES[item['tag']];r=t.questions(prompts)[item['index']]
    with zipfile.ZipFile(file)as archive:raw=archive.read(r['id']+'.jpg')
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    assert hashlib.sha256(raw).hexdigest()==item['src']
    init,s,e,start,templ,cut=p.prefix(net,proc,im)
    question=r['qs'][item['which']]
    f,_,_,_=p.prep(net,proc,im,question['q'],style)
    assert f['input_ids'][0,cut:].tolist()==item['expected']
    y={k:(v.to('cuda',dt) if v.is_floating_point() else v.cuda())for k,v in f.items() if torch.is_tensor(v)}
    seq=[];lens=[]
    def record(mod,args,out):
        seq.append(out.reshape(-1,out.size(-1))[-1].float().clone())
        lens.append(list(args[0].shape))
    hook=net.lm_head.register_forward_hook(record)
    try:
        z=net.generate(**y,max_new_tokens=24,do_sample=False,num_beams=1,repetition_penalty=1.,use_cache=True)
        n=y['input_ids'].size(1);ids=z[0,n:].tolist();lim=next((u for u,j in enumerate(ids)if j in net.stop_r5),len(ids));nat=ids[:lim]
        r1=seq[:];l1=lens[:];seq.clear();lens.clear()
        pa=p.Replay(init,s,e,start)
        replay=p.answer(net,proc,pa,y['input_ids'][:,cut:])[0]
        r2=seq[:];l2=lens[:]
    finally:hook.remove()
    stored=item['original'];idx=len(item['prev'])
    out=dict(native_ids=nat,replay_ids=replay['ids'],native_stored=nat==stored['native']['ids'],replay_stored=replay['ids']==stored['replay']['ids'],
           same=nat==replay['ids'],native_shape=l1,replay_shape=l2)
    seq=[]
    for k,(z1,z2) in enumerate(zip(r1,r2)):
        if k and nat[:k]!=replay['ids'][:k]:break
        a=z1.double();b0=z2.double()
        def analyze(x):
            u=x.topk(2);return dict(top=u.indices.tolist(),gap=float(u.values[0]-u.values[1]))
        seq.append(dict(native=analyze(a),replay=analyze(b0),maxerr=float((a-b0).abs().max()),kl=float((a.softmax(0)*(a.log_softmax(0)-b0.log_softmax(0))).sum())))
    out['steps']=seq
    return out
@torch.inference_mode()
def main():
    job,folder,mode=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False)
    if 'PHASE_MEM' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['PHASE_MEM']),0)
    items=targets(Path(folder));net,proc=ad.load('gemma')
    fp32buf={k:list(z.shape) for k,z in net.named_buffers() if z.dtype==torch.float32}
    dt=torch.bfloat16
    if mode=='fp32':
        dt=torch.float32;net.to(dtype=dt);p.b.DT=dt;t.DT=dt
    write(d/'env.json',dict(**ad.identity(net),script=sha(__file__),prefix=sha(p.__file__),argv=sys.argv,
          audit=sha(old.__file__),fp32_buffers=fp32buf,mode=mode,input=sha(Path(folder)/'env.json')))
    st=time.time()
    for j,u in enumerate(items):
        r=inputs(net,proc,u,dt);ctrl=old.measure(net,proc,u,dt)
        write(d/f'i{j:04d}.json',dict(src=u['src'],qid=u['qid'],arm=mode,initial=u['initial_same'],length=len(u['prev']),test=r,control=ctrl))
        print(j,r['native_stored'],r['replay_stored'],r['same'],ctrl['kv_err'],ctrl['suffix_error'],round(time.time()-st,1))
    print('completed',len(items))
if __name__=='__main__':main()