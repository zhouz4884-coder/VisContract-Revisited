"""Paired support fidelity and microprofile plus measured end-to-end readout.
Use 10 locked Doc-A input pages. Warm model and packed file resident, each call starts with fresh suffix KV."""
import sys,torch,time,json,statistics
from pathlib import Path
from bank import sha,write
import thinstore as t, packed_read as pr,alc
from benchmark_fixed import measure
from bounded_score import stream
ref=t.score
audit=[]
def compared(q,k,w,s):
    v=ref(q,k,w,s);z=stream(q,k,w,s);n=(k.shape[1]+3)//4
    rec=dict(max_error=float((v-z).abs().max()),difference=int((~torch.isin(t.choose(v,n),t.choose(z,n))).sum()),budget=n)
    assert rec['max_error']<1e-5
    audit.append(rec);return z
@torch.inference_mode()
def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False)
    files={p:sha(p) for p in ['tile_bench.py','bounded_score.py','benchmark_fixed.py','thinstore.py','alc.py','packed_read.py']}
    write(d/'env.json',dict(**t.env(),scripts=files,argv=sys.argv))
    tk,net=t.init();rows=t.questions('two32.json')[:int(sys.argv[2])]
    print('loaded',flush=True);start=time.time()
    for j,r in enumerate(rows):
        ts=t.suffix(tk,r['qs'][0]['q'],'doc');obs=[]
        for style,code,policies in [('alc','m1',['all','route','bounded']),('lp','twelve',['all','route','bounded']),('lp','two64',['all'])]:
            path=Path('CF32' if style=='alc' else 'LB32')/f'{j:03d}_{code}.lkv'
            startload=t.times();page=(alc.Vault if style=='alc' else pr.File)(path);ms=(t.times()-startload)*1000.
            info={k:dict(kind=style,tag=code+'-'+k,src=sha(path),ref_bytes=(page.n+page.S)*28*2048,load_ms=ms,runs=[]) for k in policies}
            prior=None
            for k in policies:
                t.score=compared if k=='bounded' else ref
                warm=measure(net,tk,page,ts,'route' if k=='bounded' else k,style)
                if k=='route':prior=warm
                if k=='bounded':
                    info[k]['audit']=dict(**audit[-1],same_answer=prior['ids']==warm['ids'] and prior['eos']==warm['eos'])
            for h in range(int(sys.argv[3])):
                for k in (policies if (j+h)%2==0 else policies[::-1]):
                    t.score=stream if k=='bounded' else ref
                    z=measure(net,tk,page,ts,'route' if k=='bounded' else k,style)
                    if info[k]['runs']:assert z['ids']==info[k]['runs'][0]['ids']
                    info[k]['runs'].append(z)
            obs.extend(info.values());del page
            t.score=ref
        write(d/f'i{j:04d}.json',dict(id=r['id'],key=r['qs'][0]['id'],arms=obs));print(j+1,round(time.time()-start,2))
    print('completed',len(rows))
if __name__=='__main__':main()
