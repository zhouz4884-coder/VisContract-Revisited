"""Same-input causality audit on R11 Qwen, no answers scored or emitted."""
from run11d import *
import aa10_ops as op,aa10_repair as repair
import qcenter11b as center
refop=mech11._diag4
def ratio(a,b):return (a-b).abs()/(op.ATOL+op.RTOL*b.abs())
def diagnose(native,mod,q,k,v,alt,s,e,mask,y,kw,audit=False):
    out=refop(native,mod,q,k,v,alt,s,e,mask,y,kw,False)
    if [ctrl.phase,ctrl.step,mod.layer_idx]!=site:return out
    scale=kw['scaling'];txt=mask[...,e:]
    args=(q,k,alt,v,txt,s,e,scale)
    a,_,old,direct,_,_,_=repair._local(*args)
    u,_,st,whole,ai,aj=center.local(*args)
    p=ratio(old,direct);r=ratio(st,whole)
    j=mod.layer_idx
    row=dict(layout=layout,mode=mode,phase=ctrl.phase,step=ctrl.step,layer=j,size=old.numel(),bad=(p>1).sum().item(),new_bad=(r>1).sum().item(),
             old=float(p.max()),new=float(r.max()),abs_old=float((old-direct).abs().max()),abs_new=float((st-whole).abs().max()))
    if max(row['old'],row['new'])>1 or j in (15,24,25,27):
        ki=torch.cat([k[:,:,:s],alt,k[:,:,e:]],2)
        true=op.reference(q,k,ki,v,mask,s,e,scale)
        _,_,decomp,joint,_,_,_=repair._local(*args,compute_dtype=torch.float64)
        zj,zi,tx,_,_=center.components(*args)
        m0=zj.amax(-1);m1=zi.amax(-1);mt=tx.amax(-1)
        worst=int(p.flatten().argmax());d=q.size(-1);ti=(worst//d)%q.size(-2);h=(worst//d)//q.size(-2)
        row.update(ref_split=float((true-decomp).abs().max()),ref_joint=float((true-joint).abs().max()),
           old_fp64=float((true-old).abs().max()),direct_fp64=float((true-direct).abs().max()),
           new_fp64=float((true-st).abs().max()),whole_fp64=float((true-whole).abs().max()),
           old_ratio_to64=float(ratio(old,true).max()),new_ratio_to64=float(ratio(st,true).max()),direct_ratio_to64=float(ratio(direct,true).max()),
           whole_ratio_to64=float(ratio(whole,true).max()),max_score=float(torch.maximum(torch.maximum(m0,m1),mt).amax()),
           worst=[h,ti,worst%d],maxima_worst=[float(z[0,h,ti])for z in [m0,m1,mt]],
           vals=[float(z.flatten()[worst])for z in [old,direct,st,whole,true]])
    stats.append(row)
    return out
@torch.no_grad()
def test(job):
    global stats,layout,mode,ctrl,site
    enter();torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(1)
    folder=Path(job);folder.mkdir()
    m=x.make_model('Q')
    write(folder/'env.json',make_env(m))
    mech11._diag4=diagnose
    for seqid in [0,1]:
        bank=Archive('BankQ',m,seqid,['Q_rot']);p=bank.p
        pilot=rd(Path('TestQ2')/f'i{seqid:02d}.json')['entries']['Q_rot']['intervention']['mech']['layouts']
        for layout in ('12','21'):
            arms=[bank.get('Q_rot',layout,g)[0][1]for g in ['0','IP']]
            stats=[]
            for mode,role in pilot[layout]['diagnostics']['roles'].items():
                if role.get('maxima',{}).get('ratio',0)<=1:continue
                site=role['worst_at']['ratio'];kind,i,j=mech11.qfields(mode)
                ctrl=mech11._Q(p,arms[j],arms[i],kind,audit=True,probe=False)
                history=p.histories()
                if site[0]=='own':
                    first=mech11._dec(ctrl,p,history[0],True,'first')[0]
                    seq=p.seq(1,first['answers'][0]['text'])
                else:seq=history[int(site[0]=='fixed')]
                v=mech11._dec(ctrl,p,seq,site[0]!='fixed',site[0])[0]
                u=stats[-1];assert u['mode']==mode
                u['site']=site;u['orig']=role['maxima']['ratio']
                u['exact_replay']=abs(u['orig']-u['old'])<1.e-7 and v['ids'][0]==pilot[layout]['answers'][mode]['sequence'][site[0]]['ids']
                print(seqid,layout,mode,site,u['old'],u['new'],u.get('ref_split'),u['exact_replay'],flush=True)
            write(folder/f'i{seqid:02d}_{layout}.json',stats)
    print('completed',job)
if __name__=='__main__':test(sys.argv[1])
