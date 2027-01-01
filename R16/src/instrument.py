"""Extra instrumentation for S3, after the sealed primary run. Does not use answer labels.
Reads locked prefixes and checks exact matched replay of first scores. No model editing beyond
the original donor arms. Report measured changes, not a new efficacy comparison."""
import sys,time,math,hashlib
from pathlib import Path
from run16 import *
from loader import load as original
from loader_L import load as third
def main(t):
    m=(third if t=='L' else original)(t)
    folder=Path('out')/('formal_'+t)
    panel=folder/'dev_text'
    dst=Path('private')/('instrument_'+t)
    dst.mkdir(exist_ok=True)
    assert (panel/'core.complete').is_file()
    lock=read('formal/lock_L.json'if t=='L'else 'formal/lock.json')
    for f,h in lock['files'].items():assert sha(f)==h
    data=panels('dev');deep=layerset(data)
    eng=Engine(m);eng.sel=lock['models'][t]['layer']
    keyset=[k for k in data if k[0]in deep]
    tick=time.time()
    for ix,k in enumerate(keyset):
        path=dst/('_'.join(k)+'.json')
        if path.exists():continue
        ref=read(panel/'main'/path.name)
        items=data[k]
        o=render(m.proc,t,items,'text')
        eng.set(o,items)
        v=eng.prefix()
        mir=take(v,eng.mirror)
        refs={};records={}
        def get(xs,label,norm):
            cap={j:[]for j in range(len(m.lm.layers))}
            def make(j):
                def tap(mod,inps,out):
                    cap[j].append(out.detach())
                return tap
            handles=[layer.self_attn.o_proj.register_forward_hook(make(i))for i,layer in enumerate(m.lm.layers)]
            try:
                ck=eng.ask(xs)
                z,_=eng.end(ck)
            finally:
                for handle in handles:handle.remove()
            expected=[r for r in ref['obs']if r['arm']==label]
            assert [r['input_sha']for r in expected]==o['input_sha']
            zz=z[:,eng.cand].reshape(4,4,4)
            difference=float((zz-torch.tensor([v['scores']for v in expected],device='cuda')).abs().max())
            pred=z.argmax(-1).tolist()
            assert difference==0 and pred==sum((r['first_id']for r in expected),[]),(label,difference)
            scores=[]
            for j,pair in cap.items():
                assert len(pair)==2 and pair[1].shape[1]==1
                if label=='N':refs[j]=pair
                # Euclidean change over the complete question and at its final prompt position.
                vals=[(u.float()-w.float()).square().sum((1,2))for u,w in zip(pair,refs[j])]
                scores.append(torch.stack(((vals[0]+vals[1]).sqrt(),vals[1].sqrt()),1))
            change=torch.stack(scores).unflatten(1,(4,4))
            focus=change[:,:,o['focus_questions']]
            other=change[:,:,[i for i in range(4) if i not in o['focus_questions']]]
            records[label]=dict(writer_norm=float(norm.mean()),focus=cols(focus.mean((1,2))),
                      control=cols(other.mean((1,2))),max_logit_gap=difference)
        get(v,'N',torch.zeros(4))
        for label in ['Kswap','Vswap','KVswap','Kfocus','Krest','Kbox','Kother','Kearly','Kmid','Klate','Kself']:
            xs,norm=mix(label,v,None,mir,None,o);get(xs,label,norm);del xs
        alt_o=render(m.proc,t,items,'nondonor')
        eng.set(alt_o,items);alt=eng.prefix();eng.set(o,items)
        for label in ['Knull','Knorm']:
            xs,norm=mix(label,v,None,mir,alt,o);get(xs,label,norm);del xs
        write(path,records)
        if (ix+1)%8==0:print(t,ix+1,len(keyset),round(time.time()-tick),flush=True)
    rows=[read(dst/('_'.join(k)+'.json'))for k in keyset]
    assert len(rows)==96
    out=dict(tag=t,parents=48,groups=len(rows),readers=len(m.lm.layers),layer=eng.sel,peak=torch.cuda.max_memory_allocated(),sec=time.time()-tick,
        definition='Mean L2 across cells and questions at each physical reading layer after o_proj; columns whole question and last input. Writer norm is L2 over changed K and/or V entries across physical sources.',
        arms={k:dict(writer_norm=float(np.mean([x[k]['writer_norm']for x in rows])),
              max_score_gap=max(x[k]['max_logit_gap'] for x in rows),
              focus=np.mean([x[k]['focus']for x in rows],0).tolist(),
              control=np.mean([x[k]['control']for x in rows],0).tolist())for k in rows[0]})
    write(Path('formal')/(t+'_instrument.json'),out)
if __name__=='__main__':
    with torch.no_grad():main(sys.argv[1])
