"""Stronger uncompressed projected baseline. Concatenate the request to its visual embeddings before prefill.
Measure first token on the same CPU-resident sources, split vs. joint vs. hot replay and both compressed layouts."""
import torch,sys,time,json,struct,hashlib
from pathlib import Path
import projected2 as pj
from projected2 import ad,b,t,ff,fmt,write,sha
def decode(net,proc,blob,ids):
    N=256;D=2560
    assert len(blob)==1311038
    fixed=torch.tensor([struct.unpack_from('<6i',blob,32)],device='cuda')
    tokens=torch.tensor([list(blob[56:318])],dtype=torch.long,device='cuda')
    x=torch.frombuffer(bytearray(blob[318:]),dtype=b.DT).reshape(1,N,D).cuda()
    ty=torch.cat((tokens,torch.zeros_like(ids)),1)
    combined=net.model.get_input_embeddings()(torch.cat([fixed,ids],1))
    x=torch.cat([combined[:,:6],x,combined[:,6:]],1)
    z=net.model(inputs_embeds=x,token_type_ids=ty,attention_mask=torch.ones_like(ty),return_dict=True,use_cache=True)
    past=z.past_key_values
    assert past.get_seq_length()==x.size(1)
    offset=x.size(1);out=[]
    for j in range(24):
        nxt=net.lm_head(z.last_hidden_state[:,-1,:]).float().argmax(-1)
        tok=nxt.item()
        if j==0:ts=t.times()
        if tok in net.stop_r5:break
        out.append(tok)
        if j!=23:
            z=net.model.language_model(input_ids=nxt[:,None],past_key_values=past,use_cache=True,return_dict=True)
    return dict(ids=out,eos=len(out)<24,text=proc.tokenizer.decode(out,skip_special_tokens=True).strip()),ts
@torch.inference_mode()
def main():
    job=sys.argv[1];d=Path(job);d.mkdir(exist_ok=False)
    src=Path('ProjectG');rdir=Path('WRing');net,proc=ad.load('gemma')
    for k in ('vision_tower','visual','multi_modal_projector'):
        if hasattr(net.model,k):delattr(net.model,k)
        assert not hasattr(net.model,k)
    torch.cuda.empty_cache()
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),prefix=sha(ff.__file__),proj=sha(pj.__file__),
                           source=sha(src/'env.json'),ring=sha(rdir/'env.json'),vision_removed=True))
    common=(src/'shared.bin').read_bytes()
    st=time.time()
    for i in range(384):
        p=src/f'p{i:04d}';r=rdir/p.name;meta=json.loads((p/'manifest.json').read_bytes())
        blob=(p/'projected.bin').read_bytes();assert pj.digest(blob)==meta['projection_hash']
        control=meta['index']<12
        if control:
            ring=(r/'ring.bin').read_bytes();ringmeta=json.loads((r/'manifest.json').read_bytes())
            assert meta['src']==ringmeta['src'] and pj.digest(ring)==ringmeta['file']['sha']
            streams={'sqrt':pj.Joined(meta,(p/'factored.bin').read_bytes(),common),'ring':pj.Joined(meta,ring[:188]+ring[188+len(common):],common)}
            assert pj.digest(streams['sqrt'].read_bytes())==meta['full_hash'] and streams['ring'].read_bytes()==ring
        rows=[]
        for q in json.loads((p/'queries.json').read_bytes()):
            assert set(q)=={'qid','tokens'}
            ids=torch.tensor([q['tokens']],device='cuda')
            def run(arm,hot=None):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();m=torch.cuda.memory_allocated()
                a=t.times()
                if arm=='joint':y,tt=decode(net,proc,blob,ids)
                else:
                    state=hot if arm=='hot' else (pj.assemble(blob,net) if arm=='split' else fmt.File(streams[arm]))
                    y,tt=ff.answer(net,proc,state,ids)
                end=t.times()
                return dict(y=y,ms=(tt-a)*1000,total=(end-a)*1000,peak=torch.cuda.max_memory_allocated()-m)
            if control:
                if i==0:
                    for a0 in ['joint','ring','sqrt','split']:run(a0)
                trials=[]
                for rep in range(2):
                    order=['joint','ring','split','sqrt']
                    if (rep+i)%2:order=order[::-1]
                    tests={a:run(a)for a in order}
                    hot=pj.assemble(blob,net)
                    tests['hot']=run('hot',hot)
                    del hot
                    assert tests['split']['y']==tests['hot']['y']
                    trials.append(tests)
                assert all(trials[0][k]['y']==trials[1][k]['y']for k in order+['hot'])
            else:trials=[dict(joint=run('joint'))]
            rows.append(dict(qid=q['qid'],trials=trials))
        write(d/f'i{i:04d}.json',dict(src=meta['src'],set=meta['set'],index=meta['index'],rows=rows))
        print(i+1,meta['set'],round(time.time()-st,2),flush=True)
    print('completed',384)
if __name__=='__main__':main()