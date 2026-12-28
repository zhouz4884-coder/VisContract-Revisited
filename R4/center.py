"""Fixed-cardinality centre rule. One relaxed forward + one VJP for all blocks together.
Compute all-block gradients without training or inspecting individual compression masks."""
import sys,time,json,math,zipfile,hashlib,io
from pathlib import Path
import torch
import cube,bank as b,thinstore as t,v2_probe as a
from bank import write,sha,DT
def getmodel(netid):
    if netid=='25':return b.model()
    import transfer as tr
    from transformers import AutoProcessor
    tr.mp=b.D/'VLAtest/baseline_matrix_v3/data/models/Qwen3-VL-4B-Instruct/ebb281ec70b05090aa6165b016eac8ec08e71b17'
    b.MP=tr.mp
    model=tr.setup()
    conv=model.model.visual.patch_embed.proj
    assert conv.stride==conv.kernel_size and conv.padding==(0,0,0) and conv.dilation==(1,1,1) and conv.groups==1
    orig=conv.forward;tested=[]
    def call(x):
        y=torch.stack([torch.addmv(conv.bias,conv.weight.flatten(1),u) for u in x.flatten(1).unbind(0)]).reshape(x.size(0),-1,1,1,1)
        if not tested:
            assert torch.equal(y[:64],orig(x[:64].contiguous()));tested.append(True)
        return y
    conv.forward=call
    return model,AutoProcessor.from_pretrained(str(tr.mp),local_files_only=True,max_pixels=3072*32*32)
def prefix(net,proc,im):
    text=proc.apply_chat_template([dict(role='user',content=[dict(type='image',image=im)])],tokenize=False,add_generation_prompt=True)
    text=text.split('<|vision_end|>')[0]+'<|vision_end|>'
    x=proc(text=[text],images=[im],return_tensors='pt')
    f={k:(v.to('cuda',DT) if v.is_floating_point() else v.cuda()) for k,v in x.items() if k!='token_type_ids'}
    p=net.model.get_rope_index(input_ids=f['input_ids'],image_grid_thw=f['image_grid_thw'],attention_mask=f['attention_mask'])[0]
    z=torch.where(f['input_ids'][0]==net.config.image_token_id)[0]
    s=int(z[0]);e=int(z[-1])+1;n=e-s
    assert e+1==f['input_ids'].shape[1] and len(z)==n
    seq=net.model(input_ids=f['input_ids'],pixel_values=f['pixel_values'],image_grid_thw=f['image_grid_thw'],position_ids=p,use_cache=True)
    layers=len(net.model.language_model.layers)
    assert layers in (28,36)
    return [seq.past_key_values[i] for i in range(layers)],s,e,int(p[0,0,-1])+1
class Interp:
    def __init__(self,cache,s,e,states,m,theta):
        self.cache=cache;self.s=s;self.e=e;self.n=e-s;self.m=m;self.data=states
        self.theta=theta;self.alpha=math.log(self.n/self.m);self.mask=None
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx
        def row(j,text,low):
            kv=self.cache[i][j]
            x=kv[:,:,self.s:self.e] if self.theta is None else self.data[i][j][int(low)][None]
            if low:x=x[:,:,:self.m]
            return torch.cat((kv[:,:,:self.s],x,kv[:,:,self.e:],text),2)
        def fn(low):
            K=row(0,k,low);V=row(1,v,low)
            mask=t.mk_mask(1,q.shape[2],K.shape[2],[])
            if low:mask[...,self.s:self.s+self.m]=self.alpha
            return t.ORIG(mod,q,K,V,mask,**kw)[0]
        hi=fn(False)
        if self.theta is None:return hi,None
        lo=fn(True)
        gate=self.theta[i//4]
        val=hi.float()+gate*(lo.float()-hi.float())
        return val.to(DT),None
def calculate(net,ts,pos,cache,s,e,z,m,hist,theta):
    ids=torch.cat([ts,ts.new_tensor([hist])],1)
    ctl=Interp(cache,s,e,z,m,theta)
    pp=torch.arange(pos,pos+ids.shape[1],device='cuda').view(1,1,-1).expand(3,1,-1)
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl
    try:
        out=net.model.language_model(input_ids=ids,position_ids=pp,use_cache=False,return_dict=True)
        return net.lm_head(out.last_hidden_state[0,ts.shape[1]-1:]).float()
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
def trial(net,ids,pos,cache,s,e,z,m,hist,teacher,at,check):
    bcount=len(cache)//4
    theta=torch.full((bcount,),float(at),device='cuda',requires_grad=True)
    logits=calculate(net,ids,pos,cache,s,e,z,m,hist,theta)
    loss=(teacher.exp()*(teacher-logits.log_softmax(-1))).sum(-1)
    grad=torch.autograd.grad(loss.mean(),theta,retain_graph=check)[0]
    assert torch.isfinite(grad).all()
    r=dict(loss=loss.tolist(),grad=grad.tolist(),top=logits.argmax(-1).tolist())
    if check:
        r['first']=torch.autograd.grad(loss[0],theta)[0].tolist()
    return r
def main():
    name,source,qs,style,netid,lo,hi=sys.argv[1:8]
    d=Path(name);d.mkdir(exist_ok=False)
    st=time.time();net,proc=getmodel(netid);net.requires_grad_(False)
    write(d/'env.json',dict(**b.env(),script=sha(__file__),cube=sha(cube.__file__),source=sha(source),argv=sys.argv))
    print('loaded',time.time()-st,flush=True)
    nblocks=len(net.model.language_model.layers)//4
    k=round(nblocks*3/7);rho=k/nblocks
    stop=net.generation_config.eos_token_id
    if isinstance(stop,int):stop=[stop]
    rows=t.questions(qs)
    with zipfile.ZipFile(source) as z:
        oo=json.loads(z.read('index.json'))
        for j in range(int(lo),int(hi)):
            r=rows[j];item=oo[r['index']];assert r['id']==item['id']
            raw=z.read(r['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==item['sha']
            im=b.Image.open(io.BytesIO(raw)).convert('RGB')
            with torch.no_grad():
                cache,s,e,pos=prefix(net,proc,im);n=e-s;m=math.ceil(n/16)
                x,ok,_=a.feats(cache,s,e,torch.float32)
                order=a.block(x,ok,[m]).sort().values
                data=cube.compressed(cache,s,e,order)
                question=r['qs'][0];tokens=t.suffix(proc.tokenizer,question['q'],style)
                history=cube.teacher(net,cache,tokens,pos,4,stop)
                teacher=calculate(net,tokens,pos,cache,s,e,data,m,history,None).log_softmax(-1)
            torch.cuda.synchronize();t0=time.time()
            out=trial(net,tokens,pos,cache,s,e,data,m,history,teacher,rho,False)
            torch.cuda.synchronize();elapsed=time.time()-t0
            debug={}
            if name.startswith('GradD'):
                debug['high']=trial(net,tokens,pos,cache,s,e,data,m,history,teacher,0.,False)
                debug['low']=trial(net,tokens,pos,cache,s,e,data,m,history,teacher,1.,False)
            if j==int(lo):
                alt=trial(net,tokens,pos,cache,s,e,data,m,history,teacher,rho,True)
                debug['max_grad_difference']=float((torch.tensor(alt['grad'])-torch.tensor(out['grad'])).abs().max())
                assert alt['top']==out['top'] and debug['max_grad_difference']<.001
            write(d/f'i{j:04d}.json',dict(qid=question['id'],page=r['id'],src=item['sha'],N=n,m=m,k=k,rho=rho,
                history=history,teacher=teacher.argmax(-1).tolist(),primary=out,diagnostic=debug,
                grad_seconds=elapsed,peak=torch.cuda.max_memory_allocated()))
            print(j,round(time.time()-st,2),round(elapsed*1000,1),round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
            del data,cache,x,teacher
    print('completed',int(hi)-int(lo))
if __name__=='__main__':main()
