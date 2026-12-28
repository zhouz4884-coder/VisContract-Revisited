"""Same key-value table and query, once rendered and once tokenized. No synthetic reasoning labels passed to the model."""
from pathlib import Path
from PIL import Image
import torch,os,sys,time,json,io,hashlib,zipfile
import engine4 as e
from engine4 import write,digest,ORIG
def prep(m,r,mode):
    if mode=='image':return m.prepare(r)
    body=r['table']+'\n\n'+r['prompt']+'\nAnswer the question using a single word or phrase.'
    content=[dict(role='user',content=[dict(type='text',text=body)])]
    prompt=m.proc.apply_chat_template(content,tokenize=False,add_generation_prompt=True)
    if m.tag=='K':m.net.model.rope_deltas=None
    start=prompt.index(r['table']);stop=start+len(r['table'])
    inp=m.tt(prompt,return_tensors='pt',return_offsets_mapping=True,add_special_tokens=False)
    offsets=inp.pop('offset_mapping')[0]
    ids=torch.where((offsets[:,0]<stop)&(offsets[:,1]>start))[0]
    assert ids.numel()==int(ids[-1]-ids[0])+1
    assert int(offsets[ids[0],0])==start and int(offsets[ids[-1],1])==stop,(start,stop,offsets[ids[0]],offsets[ids[-1]])
    x={k:v.cuda()for k,v in inp.items() if k in ['input_ids','attention_mask']}
    assert x['input_ids'].size(1)+24<m.rule['window']
    return x,ids.cuda(),int(ids[-1])+1
def trial(m,r,mode,check):
    f,ids,cut=prep(m,r,mode);p=e.Prefix(m,f,ids,cut,r['source'])
    h=m.lm.register_forward_pre_hook(p.pos_hook,with_kwargs=True);e.functions['sdpa']=p.catch
    try:
        z=m.net(**f,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
    finally:
        e.functions['sdpa']=ORIG;h.remove()
    p.check();assert len(p.blocks)==m.L
    acts={'full':[],'none':list(range(m.L))}
    for k in ['center','left','right']:
        ix=m.rule['groups'][k];acts['drop_'+k]=ix;acts['keep_'+k]=sorted(set(range(m.L))-set(ix))
    acts['repeat']=[]
    rec={'info':e.info(p),'generated':m.native(f) if check else None}
    def run(erase):
        if erase:p.lose=p.idx
        ctl=e.Read(p,list(acts.values()),comp=not erase)
        score,y=ctl.generate()
        assert torch.equal(score[0],score[-1])and y[0]==y[-1]
        return score,dict(zip(acts,y))
    a0,u=run(False);a1,v=run(True)
    assert torch.equal(a0[0],a1[0])and u['full']==v['full']
    if check:
        b0,v0=run(True);assert v0==v and torch.equal(b0,a1)
    rec.update(thin=u,erase=v,top=bool(z.argmax()==a0[0].argmax()),drift=float(e.kl(torch.stack([z,a0[0]]))[1]))
    return rec
@torch.inference_mode()
def main():
    name,key=sys.argv[1:3];d=Path(name);d.mkdir(exist_ok=False)
    m=e.Model(key);st=time.time()
    f='pair64.zip';q='pair64.json'
    write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,archive=digest(f),questions=digest(q)))
    with zipfile.ZipFile(f)as arc:
        meta=json.loads(arc.read('index.json'))
        items=json.loads(Path(q).read_bytes())
        assert len(meta)==len(items)==64
        for j,x in enumerate(items):
            i=meta[x['index']];blob=arc.read(str(x['id'])+'.jpg')
            assert str(i['id'])==str(x['id'])and i['sha']==hashlib.sha256(blob).hexdigest()
            r=dict(prompt=x['q'],style='chart',table=x['text'],source=i['sha'],image=Image.open(io.BytesIO(blob)).convert('RGB'))
            result={mode:trial(m,r,mode,j%8==0)for mode in ['image','text']}
            result.update(qid=x['qid'],src=i['sha'],index=j)
            write(d/f'i{j:04d}.json',result)
            print(j+1,round(time.time()-st,1),result['image']['info']['n'],result['text']['info']['n'],flush=True)
    print('completed',64)
if __name__=='__main__':main()