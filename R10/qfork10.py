"""Identical stored Qwen endpoint, same tokens. Audit numerical effect of the decoding mask without modifying either original."""
import qq10,qq10_8,torch,hashlib,sys
from codec10 import *
def trace(m,p,tables,seq,cache_mode,mask):
    state=m.tr.DynamicCache()
    if cache_mode:
        for i,(k,v)in enumerate(tables):state.update(k,v,i)
    x=torch.tensor([seq],device='cuda');steps=[];past=0
    allops=m.attention;old=allops['sdpa']
    layers=[]
    def att(mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx
        if not cache_mode:
            k=torch.cat((tables[i][0],k),2);v=torch.cat((tables[i][1],v),2)
        g=k.size(2)-q.size(2);n=q.size(2)
        assert g==p.start+past
        if n>1 or mask=='zero':
            m0=torch.zeros((1,1,n,g+n),dtype=q.dtype,device='cuda')
            if n>1:m0[:,:,:,-n:]+=torch.full((n,n),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
        else:m0=None
        kw.pop('is_causal',None)
        y,w=old(mod,q,k,v,m0,is_causal=False,**kw)
        layers.append((q[:,:,-1].detach().clone(),k[:,:,-1].detach().clone(),v[:,:,-1].detach().clone(),y[:,-1].detach().clone()))
        return y,w
    allops['sdpa']=att
    try:
        for f in range(4):
            start=p.start+p.delta+past;n=x.size(1)
            xyz=torch.arange(start,start+n,device='cuda')[None,None,:].expand(3,1,-1)
            out=m.lm(input_ids=x,position_ids=xyz,past_key_values=state,use_cache=True,return_dict=True)
            state=out.past_key_values;z=m.net.lm_head(out.last_hidden_state[:,-1:]).float()[0,0];v,i=z.topk(2)
            t=z.argmax();steps.append(dict(arg=int(t),top=i.tolist(),gap=float(v[0]-v[1]),z=H(blob(z))))
            past+=n;x=t.view(1,1)
            if int(t)in m.ends:break
    finally:allops['sdpa']=old
    return steps,layers
@torch.no_grad()
def run(job):
    d=Path(job);d.mkdir()
    m=qq10.load()
    src=Path('QEight125');j=33
    a=rd(src/f'i{j:04d}.json');assert a['i']==40 and W['dev'][j]['i']==40 and a['src']==W['dev'][j]['src']
    identity=a['layout_ids']['CF_LS'];prev=a['results'][identity]['answers'];meta=a['layout_cost'][identity][0]
    assert identity.startswith('6de36a78') and meta['sha'].startswith('1ecc5af1')
    f=src/f'page{j:03d}'/(meta['sha']+'.bin');assert digest(f)==meta['sha']
    (_,tables),codes,logical=blocks(f.read_bytes(),m.rule)
    assert codes==meta['layout']
    p=qq10.from_archive(m,a['s'],a['N'],a['delta'],a['src']);assert p.start+p.delta==logical
    qs=qmeta(j);x=qq10.suffix(p,qs[0]['q'],prev['sdpa00'][0]['y']['text'],qs[1]['q'])
    assert qq10_8.sha_ids(x)==prev['sdpa00'][1]['history_sha']
    ctrl={}
    for branch in ['cache00','sdpa00']:
        z,y,top,_=qq10_8.launch(p,tables,tables,branch,x,4)
        ctrl[branch]=dict(result=y,trajectory=qq10_8.first_trace(top))
        assert y==prev[branch][1]['y']
    logs={};layers={}
    for kind in [True,False]:
        for mask in ['none','zero']:
            k=str(int(kind))+'_'+mask;logs[k],layers[k]=trace(m,p,tables,x,kind,mask)
    diffs={}
    for k,v in layers.items():
        out=[]
        for i,(a0,b0)in enumerate(zip(layers['1_none'],v)):
            q1=[float((a.float()-b.float()).abs().max())for a,b in zip(a0,b0)]
            if max(q1)>0:out.append([i//28,i%28,*q1])
        diffs[k]=out
    write(d/'trace.json',dict(j=j,src=a['src'],layout=identity,archive=meta['sha'],common=qq10_8.sha_ids(x),
        native=ctrl,paths=logs,diff_cols=['step','reader','Q','K','V','attention'],diffs=diffs))
    print('completed',job)
if __name__=='__main__':run(sys.argv[1])