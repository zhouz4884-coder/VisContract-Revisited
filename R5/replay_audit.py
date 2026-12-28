"""Diagnose the five Gemma-3 replay disagreements and matched neighbors without scoring labels.
Use exactly the same BF16 weights and inputs cast to FP32 for a same-device precision control."""
from pathlib import Path
import torch,sys,json,io,zipfile,hashlib,time
import physical3 as p
from physical3 import ad,b,t,write,sha
def targets(folder):
    items=sorted(folder.glob('p*/page.json'));todos=[]
    for j,f in enumerate(items):
        page=json.loads(f.read_bytes());ref=json.loads(f.with_name('reference.json').read_bytes())
        for h,(q,ctrl) in enumerate(zip(page['questions'],ref['rows'])):
            r=ctrl['native'];u=ctrl['replay'];assert q['qid']==ctrl['qid']
            same=r['ids']==u['ids'] and r['end']==u['eos']
            if not same:
                # Compare the exact diverging history. Neighbor receives the same number of teacher tokens if present.
                n=0
                for x,y in zip(r['ids'],u['ids']):
                    if x!=y:break
                    n+=1
                for i in [h,1-h]:
                    q0=page['questions'][i];z=ref['rows'][i];prev=z['native']['ids'][:n]
                    todos.append(dict(tag=page['tag'],src=page['src'],index=page['ordinal'],qid=q0['qid'],which=i,initial_same=i!=h,
                                     prev=prev,original=z,expected=q0['tokens']))
    assert len(todos)>0
    return todos
def measure(net,proc,item,dt):
    tag=item['tag'];idx=item['index'];src,qs,style=p.SOURCES[tag]
    with zipfile.ZipFile(src)as archive:
        row=t.questions(qs)[idx];q=row['qs'][item['which']];raw=archive.read(row['id']+'.jpg')
    assert q['id']==item['qid'] and hashlib.sha256(raw).hexdigest()==item['src']
    im=p.Image.open(io.BytesIO(raw)).convert('RGB')
    full,s,e,cut=p.prep(net,proc,im,q['q'],style)
    assert full['input_ids'][0,cut:].tolist()==item['expected']
    def send(d):return {k:(v.to('cuda',dt) if v.is_floating_point()else v.cuda())for k,v in d.items() if torch.is_tensor(v)}
    y=send(full);before=y['input_ids'].shape[1]
    if item['prev']:
        for k,v in [('input_ids',item['prev']),('attention_mask',[1]*len(item['prev'])),('token_type_ids',[0]*len(item['prev']))]:
            if k in y:y[k]=torch.cat([y[k],y[k].new_tensor([v])],1)
    out=net(**y,use_cache=True,logits_to_keep=1,return_dict=True)
    fullz=out.logits[0,-1].clone().float()
    fullcache=[(k[:,:,:cut].contiguous().clone(),v[:,:,:cut].contiguous().clone()) for k,v in [out.past_key_values[h][:2]for h in range(net.L)]]
    del out
    def prefix(cache):
        a=ad.Control(net,cache,before-cut)
        return ad.forward(net,cut,y['input_ids'][:,cut:],a)[0,-1].float()
    tpl=p.prep(net,proc,im,'','text')[0]
    short=send(tpl)
    for key in ('input_ids','attention_mask','token_type_ids'):
        if key in short:
            short[key]=short[key][:,:cut].contiguous()
            assert torch.equal(short[key],y[key][:,:cut])
    assert torch.equal(y['pixel_values'],short['pixel_values'])
    b0=net.model(**short,use_cache=True,return_dict=True)
    cc=[b0.past_key_values[h][:2] for h in range(net.L)]
    d=torch.stack([(x-z).float().abs().amax()for a,b0_ in zip(cc,fullcache)for x,z in zip(a,b0_)])
    def score(z):
        top=z.topk(2)
        return dict(top=top.indices.tolist(),margin=float(top.values[0]-top.values[1]),
                max_logit_err=float((z-fullz).abs().max()),kl=float((fullz.double().softmax(0)*(fullz.double().log_softmax(0)-z.double().log_softmax(0))).sum()))
    z0=prefix(fullcache);z1=prefix(cc)
    assert torch.equal(z1,prefix(cc))
    # Full teacher path compared at the same complete input shape and repeated after changing suffix ids.
    alt={k:v.clone()for k,v in y.items()};alt['input_ids'][:,cut:]=alt['input_ids'][:,cut:].flip(-1)
    assert not torch.equal(alt['input_ids'],y['input_ids'])
    swap=net.model(**alt,use_cache=True,return_dict=True)
    suffix_error=max(float((a-v[:,:,:cut]).float().abs().max())for h,kv in enumerate(fullcache)for a,v in zip(kv,swap.past_key_values[h][:2]))
    return dict(full=score(fullz),same_prefix=score(z0),short_prefix=score(z1),suffix_error=suffix_error,kv_err=float(d.max()),dup=True)
@torch.inference_mode()
def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False);src=Path(sys.argv[2]);items=targets(src)
    net,proc=ad.load('gemma');write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,probe=sha(__file__),base=sha(p.__file__),num=len(items)))
    st=time.time()
    for dt in (torch.bfloat16,torch.float32):
        net=net.to(dtype=dt)
        b.DT=dt;t.DT=dt
        for i,u in enumerate(items):
            u[str(dt)]=measure(net,proc,u,dt)
            print(dt,i,u[str(dt)]['suffix_error'],u[str(dt)]['kv_err'],u[str(dt)]['short_prefix']['max_logit_err'],round(time.time()-st,1),flush=True)
    for i,u in enumerate(items):write(d/f'i{i:04d}.json',u)
    print('completed',len(items))
if __name__=='__main__':main()