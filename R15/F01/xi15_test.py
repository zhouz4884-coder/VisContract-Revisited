"""Synthetic-only FP64 checks for xi15."""
import os
if os.name=='nt':os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch, math,json
import xi15 as a
def main():
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    torch.manual_seed(1501);dev=torch.device('cpu')
    cert=[]
    for n,h,g,d in [(5,2,3,8),(1,2,1,4),(30,3,2,14),(267,1,8,32),(301,4,7,32)]:
        H=h*g
        x=torch.randn
        W=x(60,H*d).bfloat16()
        K=x(h,n,d);bf=x(h,n,d);Mu=bf.mean(1)
        U=bf+x(h,n,d)*.3
        V=(Mu[:,None,:]+1.75*(U-Mu[:,None,:])).bfloat16().double()
        query=x(H,d).bfloat16()
        logits=x(H,n)
        logt=x(H)
        alpha=(logits.logsumexp(-1)-logt).sigmoid()
        text=x(H,d)
        zstar=torch.stack([K[i//g]@query[i].double()/math.sqrt(d) for i in range(H)])
        Vstar=torch.stack([zstar[i].softmax(-1)@bf[i//g]for i in range(H)])
        raw=logits.softmax(-1)
        beta=torch.rand(H)+.5
        full=(logits*beta[:,None]).softmax(-1)
        target={}
        for name,p in [('raw',raw),('half',.5*(raw+full)),('full',full),('exact',zstar.softmax(-1))]:
            v=torch.stack([p[i]@V[i//g]for i in range(H)])
            target[name]=text+alpha[:,None]*(v-text)
        tq=(zstar.logsumexp(-1)-logt).sigmoid()
        ref=dict(zstar=zstar,vstar=Vstar,astar=tq)
        targets=dict(L=target['exact'], RV=text+alpha[:,None]*(Vstar-text),RAV=text+tq[:,None]*(Vstar-text))
        hist={k:{name:float((W.double()@(ref-x).flatten()).square().sum()/300)for name,x in target.items()} for k,ref in targets.items()}
        hist.update(scale=300.,model='toy',layer=0)
        low=dict(alpha=alpha,z=logits,scale=1/math.sqrt(d),q=query,text=text,logt=logt,base=target['raw'].bfloat16())
        pr=dict(beta=beta.tolist(),scale=300.)
        r=a.site(low,ref,K,bf,V,U,Mu,W,dict(weight=torch.ones(W.shape[0]),eps=1e-6),pr,hist,.34,1.75,0,0,dev)
        assert r['max_old_abs_error']<1e-10
        assert abs(r['post']['original']['sharp']['xi'])<1e-12
        for k in ('pre','cast','write','postnorm_ideal'):
            assert r[k]['error']<1e-9
        for k in ('actual','unit','ideal_decode','amplify_original','original'):
            assert r['post'][k]['error']<1e-9
        for ax,(j1,j2) in a.PAIRS.items():
            t=r['post']['actual']
            assert abs(t[ax]['xi']-sum(r['xi_gain'][ax].values()))<1e-9
            m=r['mirror']
            assert abs((m[a.NAMES[j2]][3]-m[a.NAMES[j1]][3])-(t['loss'][a.NAMES[j1]][1]-t['loss'][a.NAMES[j2]][1]))<1e-9
        json.dumps(r,allow_nan=False)
        json.dumps(a.summary([dict(r,layer=i)for j in range(12) for i in range(28)],'Q'),allow_nan=False)
        cert.append(r['max_old_abs_error'])
    print(json.dumps(dict(synthetic='passed',cases=len(cert),max_reconstruction=max(cert))))
if __name__=='__main__':main()
