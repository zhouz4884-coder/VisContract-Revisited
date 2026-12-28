"""Token decision checks. Four constant-size schedules checked in a single teacher-forced pass.
The sparse candidates never consume any task label. We keep the distinction between mathematical and numerical equality."""
import hashlib,sys,torch,time,zipfile,math
from pathlib import Path
import once_eval as o
import center as c
b=c.b;t=c.t
@torch.inference_mode()
def main():
    job,src,qf,netid,masks=sys.argv[1:6];d=Path(job);d.mkdir(exist_ok=False)
    codes=list(map(int,masks.split(',')));assert len(codes)==4
    net,proc=c.getmodel(netid)
    write=b.write;write(d/'env.json',dict(**b.env(),script=b.sha(__file__),argv=sys.argv))
    rows=t.questions(qf)[:12];start=time.time()
    eos=net.generation_config.eos_token_id
    if isinstance(eos,int):eos=[eos]
    stops=torch.tensor(eos,device='cuda')
    with zipfile.ZipFile(src) as ar:
        for j,r in enumerate(rows):
            im=b.Image.open(b.io.BytesIO(ar.read(r['id']+'.jpg'))).convert('RGB')
            cache,s,e,pos=c.prefix(net,proc,im)
            x,ok,_=c.a.feats(cache,s,e,torch.float32);m=math.ceil((e-s)/16)
            order=c.a.block(x,ok,[m]).sort().values
            banks=c.cube.compressed(cache,s,e,order)
            q=r['qs'][0];ts=t.suffix(proc.tokenizer,q['q'],'doc')
            actions=torch.tensor([0]+codes+[codes[0]],device='cuda')
            ctl=o.Switch(cache,s,e,banks,m,actions);ctl.pos=pos
            names=['teacher']+list(map(str,codes))+['copy']
            # Generate freely for diagnostic cross-check only. A deployed calibration can obtain its teacher
            # sequence from a previously saved reference (one teacher, no search).
            ans,_=t.forward(net,proc.tokenizer,ctl,ts,names,ctl,24)
            teacher=ans['teacher'];assert ans['copy']==ans[names[1]]
            h=teacher['ids'][:23]
            full=torch.cat([ts,ts.new_tensor([h])],1)
            pp=torch.arange(pos,pos+full.size(1),device='cuda').view(1,1,-1).expand(3,len(actions),-1)
            ctl2=o.Switch(cache,s,e,banks,m,actions)
            t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl2
            try:
                y=net.model.language_model(input_ids=full.expand(len(actions),-1),position_ids=pp,use_cache=False,return_dict=True)
                logits=net.lm_head(y.last_hidden_state[:,ts.shape[1]-1:]).float()
            finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
            assert torch.equal(logits[1],logits[-1])
            lp=logits.log_softmax(-1);p=lp[0].exp()
            a0=logits[0].argmax(-1)
            Y=ts.new_tensor(teacher['ids']+([eos[0]] if teacher['eos'] else []))
            def agree(z):
                return ((z==Y)|((z[...,None]==stops).any(-1)&(Y[...,None]==stops).any(-1))).all(-1)
            assert a0.numel()==Y.numel()
            controls={}
            for i,k in enumerate(names[1:-1],1):
                v=logits[i];agreement=bool(agree(v.argmax(-1)))
                same=ans[k]==teacher
                kl=(p*(lp[0]-lp[i])).sum(-1).clamp_min(0)
                p1,p2=p.topk(2,-1).values.unbind(-1)
                mid=(p1+p2)*.5
                tau=p1*(p1/mid).log()+torch.special.xlogy(p2,p2/mid)
                controls[k]=dict(forced=agreement,free=same,kl=kl.mean().item(),min_margin_kl=float(tau.min()),
                  certified=bool(agree(a0) and (tau>kl+1e-5).all()),truncated=not ans[k]['eos'])
            write(d/f'i{j:04d}.json',dict(key=q['id'],ref_ok=bool(agree(a0)),controls=controls,
                gold_length=len(Y),all_outputs={k:ans[k]['ids'] for k in names[:-1]}))
            del cache,banks,x,ctl,ctl2,logits,lp
            print(j,round(time.time()-start,1),flush=True)
    print('completed',len(rows))
if __name__=='__main__':main()
