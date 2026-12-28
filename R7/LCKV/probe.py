"""Within-source access and recency controls. No changes to the prefilled states or to future-token history."""
from pathlib import Path
import hashlib,json,sys,time,math
import torch
from dataclasses import replace
import natural as n,lckv_ref as ref
def plans():
    users=set(range(5,17))
    rules={'full':(set(),'none'),'group':(users,'base'),'last':({21},'base')}
    for j in range(5,17):
        rules['single'+str(j)]=({j},'base')
        rules['restore'+str(j)]=(users-{j},'base')
    for label in ('late','strat','other','weight','near','near2'):
        for k,c in [('group',users),('last',{21})]:
            rules[label+'_'+k]=(c,label)
    rules['proxy5']=({5},'late')
    rules['proxy16']=({16},'late')
    rules['proxy20']=({20},'late')
    rules['dup']=(set(),'none')
    rules['dup_group']=(users,'base')
    return rules
class Study(ref.W10):
    def __init__(self,net,indices,rules):
        super().__init__(net.w,net.shape)
        B=len(indices)
        a=torch.zeros((22,B,len(rules),144),dtype=torch.float32)
        for j,ix in enumerate(indices):
            _,keep=n.support(ix)
            others=[u for u in keep if u<125]
            near=[u for u in keep if u<126]
            table={'base':keep,'other':n.support(ix,seed=1)[1],'late':list(range(119,127)),
                 'strat':[1+math.floor((k+.5)*126/8)for k in range(8)],'weight':keep,
                 'near':sorted(near[:7]+[126]),'near2':sorted(others[:6]+[125,126])}
            for label,t in table.items():assert min(t)>0 and max(t)<127 and len(set(t))==len(t)==8
            for k,(who,w)in enumerate(rules.values()):
                if not who:continue
                mat=torch.zeros(144);mat[1:127]=-torch.inf
                mat[table[w]]=math.log(126/8)if w=='weight'else 0.
                a[list(who),j,k,:]=mat
        self.a=a.view(22,-1,144).to(self.device)
    def _block(self,i,x,pos,pages,shifted):
        self.row=i
        return super()._block(i,x,pos,pages,shifted)
    def _attention(self,q,page,positions,shifted):
        extra=self.a[self.row].index_select(1,page.positions)
        return super()._attention(q,replace(page,bias=page.bias+extra[:,None,None,:]),positions,shifted)
@torch.inference_mode()
def run(root,out):
    assert n.sha(Path(root)/'model.safetensors')==n.SHA_WEIGHT
    f=Path(__file__).with_name('wiki96.ids.json');assert n.sha(f)==n.SHA_IDS
    data=json.loads(f.read_bytes());net=ref.load_model(root,'cuda',torch.float32)
    ids=torch.tensor(data['input_ids'],device='cuda');rules=plans();t0=time.time()
    report=dict(weights=n.SHA_WEIGHT,inputs=n.SHA_IDS,ref=n.sha(ref.__file__),driver=n.sha(n.__file__),script=n.sha(__file__),
         rules={k:[sorted(t),w]for k,(t,w)in rules.items()},samples=[])
    for i in range(0,96,4):
        x=ids[i:i+4]
        cache=net.prefill(x[:,:128],method='native',last_only=True)[1]
        model=Study(net,list(range(i,i+4)),rules)
        rows=[dict(index=j,article=data['article'][j])for j in range(i,i+4)]
        for mode in ('released','paper'):
            action='sequential' if mode=='released' else 'paper'
            z,_=model.prefill(x[:,128:-1].repeat_interleave(len(rules),0),n.expand(replace(cache,mode=mode),len(rules)),method=action)
            z=z.view(len(x),len(rules),16,-1)
            assert torch.equal(z[:,0],z[:,-2])and torch.equal(z[:,1],z[:,-1])
            values=n.stats(z,x[:,129:])
            for r,a in zip(rows,values):r[mode]=dict(zip(rules,a))
            del z,_
        report['samples'].extend(rows)
        print(i+4,round(time.time()-t0,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    with open(out,'x')as fp:json.dump(report,fp,allow_nan=False)
    print('completed',96,n.sha(out))
if __name__=='__main__':run(*sys.argv[1:])