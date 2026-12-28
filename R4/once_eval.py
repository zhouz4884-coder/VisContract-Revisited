"""Assessment only. Compare a fixed recommendation against manual and two references, not the grid."""
import sys,io,time,zipfile,json,math,torch,hashlib
from pathlib import Path
import center as c
b=c.b;t=c.t;cube=c.cube
class Switch(cube.Switch):
    def __call__(self,mod,*args,**kw):
        if mod.layer_idx==0:self.masks={}
        return super().__call__(mod,*args,**kw)
@torch.inference_mode()
def main():
    job,archive,qs,netid,lo,hi,recommended,controls=sys.argv[1:9]
    d=Path(job);d.mkdir(exist_ok=False)
    st=time.time();net,proc=c.getmodel(netid)
    b.write(d/'env.json',dict(**t.env(),argv=sys.argv,script=c.sha(__file__),backend=c.sha(c.__file__),cube=c.sha(cube.__file__)))
    L=len(net.model.language_model.layers);nblocks=L//4;k=round(nblocks*3/7)
    chosen=int(recommended);manual=(1<<k)-1
    masks=[0,0,manual,chosen]+[int(j) for j in controls.split(',') if j!='-']+[chosen]
    assert all(0<=i<2**nblocks and i.bit_count()==k for i in masks[2:])
    names=['bf','high','manual','center']+['mask'+str(j) for j in masks[4:-1]]+['copy']
    rows=t.questions(qs)
    with zipfile.ZipFile(archive) as arc:
        meta=json.loads(arc.read('index.json'))
        for j in range(int(lo),int(hi)):
            r=rows[j];item=meta[r['index']];assert r['id']==item['id']
            raw=arc.read(r['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==item['sha']
            im=b.Image.open(io.BytesIO(raw)).convert('RGB')
            cache,s,e,pos=c.prefix(net,proc,im);n=e-s;m=math.ceil(n/16)
            x,ok,_=c.a.feats(cache,s,e,torch.float32)
            ord=c.a.block(x,ok,[m]).sort().values
            blocks=cube.compressed(cache,s,e,ord)
            rr=[]
            for question in r['qs']:
                tokens=t.suffix(proc.tokenizer,question['q'],'doc')
                tags=torch.tensor(masks,device='cuda');ctl=Switch(cache,s,e,blocks,m,tags);ctl.pos=pos
                a,lg=t.forward(net,proc.tokenizer,ctl,tokens,names,ctl,24)
                assert torch.equal(lg[3],lg[-1]) and a['center']==a['copy']
                if manual==chosen:assert torch.equal(lg[2],lg[3]) and a['manual']==a['center']
                history=a['bf']['ids'][:3]
                y=cube.batch(net,cache,s,e,pos,blocks,m,tokens,history,masks[2:-1])[[0,1]+list(range(3,len(masks)))].float()
                lp=y.log_softmax(-1)
                kl=(lp[0].exp()*(lp[0]-lp)).sum(-1).clamp_min(0).mean(-1)
                loss=dict(zip(names[:-1],kl.tolist()))
                rr.append(dict(key=question['id'],output=a,kl=loss,first_stable=bool(lg[0].argmax()==y[0,0].argmax())))
            b.write(d/f'i{j:04d}.json',dict(id=r['id'],N=n,S=s+1,rows=rr,mask=dict(zip(names,masks)),image_sha=item['sha']))
            del cache,blocks,ctl
            print(j,round(time.time()-st,1),flush=True)
    print('completed',int(hi)-int(lo))
if __name__=='__main__':main()
