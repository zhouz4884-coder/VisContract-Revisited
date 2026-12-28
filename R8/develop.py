"""Development only. Test real archive serialization on one page per layout before evaluating on reused R6 documents."""
import json,time,torch,math,sys,numpy as np
from pathlib import Path
import engine4 as e,visual as v,train8 as train,bits,quant,batch8 as batch,dialog_io as dc
from engine4 import digest,write
@torch.inference_mode()
def run(job,tag):
    d=Path(job);d.mkdir(exist_ok=False);m=e.Model(tag);start=time.time()
    ref=json.loads(v.origin(tag).read_bytes());scores=train.fit(m)
    write(d/'env.json',dict(**train.env(m),driver=digest(__file__),visual=digest('visual.py'),executor=digest('batch8.py'),chat=digest('dialog_io.py'),fit=scores))
    print('fit elapsed',time.time()-start)
    for j,r in enumerate(e.iterate('doc',0,96)):
        p,x,blank=v.capture(m,r['image'],r['source'],r['style']);ranks=v.orders(p,x,False)
        z,cost=v.plan.layouts(m.rule,ref['policy']['measures'],p.n)
        order=torch.tensor(ranks['div'],device='cuda')
        acts={'full':(p.blocks,batch.neutral(p))};memo={}
        for name in ('flat','cal','last','back'):acts[name]=batch.compressed(p,order,z[name])
        for name,layout in scores['layouts'].items():acts[name]=batch.quantized(p,layout,memo)
        acts['dup']=acts['credit']
        ctl=batch.from_mask(p,list(acts.values()))
        f=v.bind(m,p,blank,r);sfx=p.suffix[0].tolist()
        a,b=ctl.answer_rows([sfx for _ in acts])
        ans=dict(zip(acts,b));assert torch.equal(a[list(acts).index('credit')],a[-1])and ans['credit']==ans['dup']
        check={}
        if j==0:
            n=p.n;s=int(p.idx[0])
            for (i,side,bit),cached in memo.items():
                raw=p.blocks[i][side][:,:,s:]
                buf=quant.encode(quant.prepare(raw,i,side),i,side,bit,True)
                y=quant.decode(buf,i,side,bit,raw.size(1),n,raw.size(-1),raw.device)
                assert torch.equal(y,cached[:,:,s:])and torch.isfinite(y).all()
            check['pack_trials']=len(memo)
            test='Earlier question?';other=dc.check(m,r['image'],sfx,r['prompt'],test)
            seq=dc.suffix(m,other,r['prompt'],ans['full']['text'],test)
            # Padding cannot change the semantic end of the unpadded sequence.
            one=batch.from_mask(p,[acts['full']]);twice=batch.from_mask(p,[acts['full'],acts['full']])
            x1,y1=one.answer_rows([sfx]);x2,y2=twice.answer_rows([sfx,seq])
            check['pad_kl']=float(e.kl(torch.cat((x1,x2[:1]),0))[1])
            check['match']=int(y1[0]==y2[0]);check['sep']=other;check['native_2']=dc.native(m,r['image'],r['prompt'],ans['full']['text'],test)[0]['input_ids'].size(1)
            assert check['pad_kl']<0.15
        if not j%12:check['native']=m.native(f)
        write(d/f'i{j:04d}.json',dict(index=j,qid=r['qid'],source=r['source'],inputs=e.info(p),answers=ans,check=check,bill=cost))
        del p,acts,ctl,f,a,blank,memo
        print(j+1,round(time.time()-start,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',96)
if __name__=='__main__':run(*sys.argv[1:])