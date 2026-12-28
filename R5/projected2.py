"""Direct competition: reconstruct a full language prefix from post-projector embeddings vs. factor the exact common six-token prefix.
The writer has access to images. Reader is a separate process and sees only one representation per invocation."""
from pathlib import Path
import os,time,sys,math,json,hashlib,struct,torch,io,zipfile
import focus_file as ff
from focus_file import b,t,ad,fmt,write,sha
from adapters3 import DT
def digest(s):return hashlib.sha256(s).hexdigest()
def assemble(raw,net):
    magic,version,S,N,D,cut,bits,spare=struct.unpack_from('<8i',raw)
    assert (magic,version,S,N,D,cut,bits,spare)==(73721,1,6,256,2560,262,16,0)
    assert len(raw)==32+4*S+cut+2*N*D
    ids=torch.tensor([struct.unpack_from('<6i',raw,32)],device='cuda')
    tt=torch.tensor([list(raw[32+4*S:32+4*S+cut])],dtype=torch.long,device='cuda')
    z=torch.frombuffer(bytearray(raw[32+4*S+cut:]),dtype=DT).reshape(1,N,D).cuda()
    x=torch.cat([net.model.get_input_embeddings()(ids),z],1)
    out=net.model(inputs_embeds=x,attention_mask=torch.ones_like(tt),token_type_ids=tt,use_cache=True,return_dict=True)
    cache=[out.past_key_values[i][:2]for i in range(net.L)]
    assert all(k.size(2)==cut for k,v in cache)
    return ff.Replay(cache,S,cut,cut)
def metadata(net):
    return dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),prefix=sha(ff.__file__),fmt=sha(fmt.__file__))
def write_only(path,blob):
    with path.open('xb') as f:f.write(blob)
    assert path.stat().st_size==len(blob)
@torch.inference_mode()
def encode(job,model,original):
    d=Path(job);d.mkdir(exist_ok=False)
    prev=Path(original);env=json.loads((prev/'env.json').read_bytes())
    net,proc=ad.load(model);assert model=='gemma'
    write(d/'env.json',dict(**metadata(net),source=sha(prev/'env.json')))
    shared=None;st=time.time();j=0
    for tok in env['argv'][5].split(','):
        tag,lo,hi=tok.split(':');src,_,_=ff.SOURCES[tag]
        with zipfile.ZipFile(src) as z:
            idx=json.loads(z.read('index.json'))
            for i in range(int(lo),int(hi)):
                page=prev/f'p{j:04d}';rec=json.loads((page/'page.json').read_bytes())
                data=z.read(idx[i]['id']+'.jpg')
                assert rec['index' if 'index'in rec else 'ordinal']==i and rec['tag']==tag and rec['src']==digest(data)
                im=ff.Image.open(io.BytesIO(data)).convert('RGB')
                f,s,e,cut=ff.prep(net,proc,im,'','text')
                assert s==rec['s']==6 and e==cut==rec['pos']==262
                assert bool((f['attention_mask'][0,:cut]==1).all())
                folder=d/f'p{j:04d}';folder.mkdir()
                a=t.times()
                z0=net.model.get_image_features(f['pixel_values'].to('cuda',DT)).to(DT)
                assert z0.shape==(1,256,2560)
                blob=struct.pack('<8i',73721,1,s,e-s,2560,cut,16,0)+struct.pack('<6i',*f['input_ids'][0,:s].tolist())+bytes(f['token_type_ids'][0,:cut].tolist())+fmt.raw(z0)
                write_only(folder/'projected.bin',blob)
                project_ms=(t.times()-a)*1e3
                desc=dict(projection_hash=digest(blob),projection=len(blob),src=rec['src'],set=tag,index=i,project_ms=project_ms)
                if i-int(lo)<2:
                    base,*other=ff.prefix(net,proc,im);got=assemble(blob,net)
                    desc['kv_error']=max((x-y).abs().max().item()for xs,ys in zip(base,got.cache)for x,y in zip(xs,ys))
                    del base,other,got
                # Byte factoring is a separate operation after the projection written above.
                packed=(page/'sqrt.bin').read_bytes()
                assert digest(packed)==rec['cost']['sqrt']['sha']
                hdr=52+4*net.L;textsz=4*s*net.L*rec['original_H']*rec['original_D']
                fixed=packed[hdr:hdr+textsz]
                if shared is None:
                    shared=fixed;write_only(d/'shared.bin',shared)
                assert fixed==shared
                slim=packed[:hdr]+packed[hdr+textsz:]
                assert slim[:hdr]+shared+slim[hdr:]==packed
                write_only(folder/'factored.bin',slim)
                desc.update(full_hash=digest(packed),slim_hash=digest(slim),slim=len(slim),shared=textsz,header=hdr,shared_hash=digest(shared))
                write(folder/'manifest.json',desc)
                write(folder/'queries.json',rec['questions'])
                write(d/f'i{j:04d}.json',desc)
                j+=1;print(j,tag,round(time.time()-st,1),desc.get('kv_error'),flush=True)
    assert j==384;print('completed',j)
class Joined:
    def __init__(self,record,part,shared):self.hdr=record['header'];self.part=part;self.shared=shared
    def read_bytes(self):return self.part[:self.hdr]+self.shared+self.part[self.hdr:]
def infer(net,proc,raw,key,ids):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    mb=torch.cuda.memory_allocated();st=t.times()
    page=assemble(raw,net) if key=='projection' else fmt.File(raw)
    t1=t.times();ans,tt=ff.answer(net,proc,page,ids)
    end=t.times();peak=torch.cuda.max_memory_allocated()-mb
    if key=='projection':
        hold=sum(q.numel()*q.element_size() for kv in page.cache for q in kv)
    else:hold=page.length
    del page
    return dict(y=ans,load_ms=(t1-st)*1e3,first_ms=(tt-st)*1e3,total_ms=(end-st)*1e3,peak=peak,kv_bytes=hold)
@torch.inference_mode()
def read(job,model,source):
    d=Path(job);d.mkdir(exist_ok=False);src=Path(source)
    net,proc=ad.load(model)
    for name in ('visual','vision_tower','multi_modal_projector'):
        if hasattr(net.model,name):delattr(net.model,name)
        assert not hasattr(net.model,name)
    torch.cuda.empty_cache()
    old=json.loads((src/'env.json').read_bytes());meta=metadata(net)
    for k in ('name','cfg','adapter','engine','revision','weights','script','prefix','fmt'):assert meta[k]==old[k]
    shared=(src/'shared.bin').read_bytes()
    write(d/'env.json',dict(**meta,source=sha(src/'env.json'),shared=digest(shared),vision_removed=True))
    i=0;st=time.time()
    for folder in sorted(src.glob('p[0-9][0-9][0-9][0-9]')):
        r=json.loads((folder/'manifest.json').read_bytes())
        qs=json.loads((folder/'queries.json').read_bytes())
        raw=(folder/'projected.bin').read_bytes()
        assert digest(raw)==r['projection_hash'] and len(raw)==r['projection']
        ctl=r['index']<12
        # Every page's split stream is checked. Timings of the two readers use an alternating order on a fixed subset.
        part=(folder/'factored.bin').read_bytes();pair=Joined(r,part,shared)
        assert digest(part)==r['slim_hash'] and digest(shared)==r['shared_hash'] and digest(pair.read_bytes())==r['full_hash']
        rows=[]
        for q in qs:
            assert set(q)=={'tokens','qid'}
            ids=torch.tensor([q['tokens']],device='cuda')
            def one(k):return infer(net,proc,raw if k=='projection' else pair,k,ids)
            trials=[]
            if ctl:
                if i==0:
                    for k in ('projection','factored'):one(k)
                for j in range(2):
                    order=['projection','factored']
                    if (r['index']+j)%2:order=order[::-1]
                    trials.append({k:one(k)for k in order})
                for k in ('projection','factored'):assert trials[0][k]['y']==trials[1][k]['y']
            else:trials=[dict(projection=one('projection'))]
            rows.append(dict(qid=q['qid'],trials=trials))
        write(d/f'i{i:04d}.json',dict(src=r['src'],index=r['index'],set=r['set'],rows=rows))
        i+=1;print(i,r['set'],round(time.time()-st,1),flush=True)
    assert i==384;print('completed',i)
if __name__=='__main__':
    if 'PHASE_MEM' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['PHASE_MEM']),0)
    if sys.argv[1]=='build':encode(*sys.argv[2:])
    elif sys.argv[1]=='read':read(*sys.argv[2:])
    else:raise ValueError(sys.argv)