"""Page- and job-level resource and pricing audits. No task scoring or old labels."""
from audit12r import *
from seal12r import mapping
import statistics as st
def charges(folder):
    rows=[];shrink=[];commands=[];flows=Counter();ledgers=[];count=Counter()
    for t,js in mapping('P0')['P0'].items():
        for j,job in enumerate(js):
            f=D/'jobs'/job/f'i{j:02d}.pack.json'
            v=rd(f);nr=v['N'];assert j==v['j']
            for co,group in v['rates'].items():
                cell=t+'_'+co
                ref=v['BF']['bytes']
                count['pages']+=1
                for label,meta in group.items():
                    cols=meta['columns']
                    # charged header includes the owner map and sizes; tails are FP16-scale/BF16 in their respective codecs
                    pre,bias,gain,code,scale,tail,pad=np.asarray([x[4:]for x in cols],np.int64).sum(0).tolist()
                    n=meta['header']+pre+bias+gain+code+scale+tail+pad
                    assert n==meta['physical'] and abs(meta['ratio']-n/ref)<1.e-10
                    rows.append(dict(cell=cell,j=j,N=nr,name=label,header=meta['header'],prefix=pre,center=bias,gains=gain,
                               codes=code,scale_min=scale,tail=tail,pad=pad,bytes=n,full=ref,ratio=n/ref,actual_bpe=meta['effective'],
                               sha=meta['sha'],new_file=meta['extra'],archive_s=v['sec']))
                    count['physical_bytes_per_layout']+=n;count['file_references']+=1
                for lp,rp in ([('24','42')]if co=='kivi'else [('12','21')]+[('A22_K'+str(g),'A22_V'+str(g))for g in range(GNUM[t])]):
                    assert group[lp]['physical']==group[rp]['physical']
                    count['equal_pairs']+=1
                if co=='kivi':
                    for m in v['meta'][co]['upstream']:
                        ledgers.append(dict(cell=cell,j=j,source='DEV',**m))
            for q in v['contraction']:
                shrink.append(dict(tag=t,j=j,**q))
    for c,x in rd(D/'calibration.lock.json')['cells'].items():
        if c.endswith('kivi'):
            for h,w in enumerate(x['upstream']):ledgers.append(dict(cell=c,j=h//(8 if c.startswith('B')else 4),source='CAL',**w))
    put_csv(folder/'paid.csv.gz',rows);put_csv(folder/'shrinkage.csv.gz',shrink)
    put_csv(folder/'external_codec.csv',ledgers)
    summary=[]
    for cell,k in sorted(set((t['cell'],t['name'])for t in rows)):
        part=[v for v in rows if v['cell']==cell and v['name']==k];assert len(part)==48
        summary.append(dict(cell=cell,layout=k,source_rows=48,**{key:st.mean(x[key]for x in part)for key in ['bytes','header','prefix','center','gains','codes','scale_min','tail','pad','full','ratio','actual_bpe']}))
    put_csv(folder/'pricing_summary.csv',summary)
    return dict(counts=dict(count),KIVI_CAL_cross=sum(x['n']for x in ledgers if x['source']=='CAL'and x['cross']),KIVI_CAL_diff=sum(x['code_diff']for x in ledgers if x['source']=='CAL'and x['cross']))
def resources(folder):
    raw=events();done={v['job']:v for v in raw if v['stage']=='end'}
    sofar=[0.,0.];last=[0.,0.];tot=[];pages=[];fails=0.
    for v in raw:
        if v['stage']!='start':continue
        n=v['job'];e=done[n];i=v['card'];sofar[i]+=e['wall']
        assert v['when']>=last[i];last[i]=e['when']
        if e['rc']!=0:fails+=e['wall']
        run=D/'jobs'/n;peak=0;tpage=[]
        if run.is_dir():
            if name=='OldQCheck' and (run/'checks.json').is_file():peak=rd(run/'checks.json')['peak']
            for j in range(48):
                f=run/f'i{j:02d}.json'
                if not f.exists():continue
                z=rd(f);peak=max(peak,z['peak']);tpage.append(z['elapsed'])
                for cell,part in z['cells'].items():
                    pages.append(dict(job=n,j=j,cell=cell,stage=z['stage'],card=i,peak=z['peak'],time_page=z['elapsed'],time_cell=part['elapsed'],
                        io_bytes=part['IO'].get('bytes_read',0),executed=sum(part['physical'].values()),planned=len(part['records']),panels=part['times']))
        else:
            for c in codeclist(v['cmd'][2]):
                for j in range(12):
                    f=D/'cal'/n/(v['cmd'][2]+'_'+c)/f'i{j:02d}.json'
                    if f.exists():
                        a=rd(f);peak=max(peak,a['peak']);tpage.append(a['elapsed'])
        tot.append(dict(name=n,card=i,tag=v['cmd'][2],stage='CAL'if v['cmd'][0].startswith('calibr')else ('NUM_CHECK' if len(v['cmd'])==3 else v['cmd'][3]),start=v['utc'],end=e['utc'],seconds=e['wall'],rc=e['rc'],n_records=len(tpage),subtotal_s=sum(tpage),
             peak_bytes=peak,mean_s=st.mean(tpage)if tpage else '',code=v['program']))
    usage=[json.loads(q)for q in (D/'jobs/resources.jsonl').read_bytes().splitlines()]
    maxuse=[max(int(t['gpu'].splitlines()[i].split(',')[0])for t in usage)for i in range(2)]
    put_csv(folder/'executions.csv',tot);put_csv(folder/'pages.csv',pages)
    return dict(card_hours=[t/3600 for t in sofar],gpu_hours=sum(sofar)/3600,elapsed_wall_h=(max(last)-min(t['when']for t in raw))/3600,
        failures=[t['name']for t in tot if t['rc']!=0],failure_hours=fails/3600,observations=len(usage),sampled_peak_MiB=maxuse,
        peak_allocated=max(t['peak_bytes']for t in tot),disk_free_min=min(t['free']for t in usage),disk_delta=max(t['free']for t in usage)-min(t['free']for t in usage),
        read_bytes=sum(t['io_bytes']for t in pages))
def cal(d):
    lock=rd(D/'calibration.lock.json');r=[];details=[];arms=[]
    for c,z in lock['cells'].items():
        p=D/z['file'];q=rd(fileok(p,z['sha']))
        for name,t in q['tables'].items():
            sc,lay=name.split('_')
            v=t['best'];r.append(dict(cell=c,scope=sc,layout=lay,k_best=v['g'][0],v_best=v['g'][1],k_edge=int(v['boundary'][0]),v_edge=int(v['boundary'][1]),ties=v['ties'],
                     raw=t['default'],fit=v['best'],margin=v['nearest'],same_loo=t['same'],held_avg=t['held_avg'],stress=t['stress']['g'],stress_j=t['stress']['j'],
                     soloK=t['soloK']['g'],soloV=t['soloV']['g'],shared_B=16 if lay!='22'else 8))
            for j in range(12):
                row=rd(fileok(p.parent/f'i{j:02d}.json',q['pages'][j]));src=row['grids'][name]
                m=t['loo'][j]
                details.append(dict(cell=c,scope=sc,layout=lay,j=j,T=row['T'],held=m['held'],default=m['held_default'],gain=m['g'],i=m['i'],boundary=m['boundary']))
                for i,a in enumerate(src['raw']):
                    arms.append(dict(cell=c,scope=sc,layout=lay,j=j,T=row['T'],candidate=i,k=q['grid'][i][0],v=q['grid'][i][1],risk=src['loss'][i],
                         by_token=a,alias=src.get('alias','-'),archive=src['sha'],vocab=src['vocab']))
    assert len(arms)==42768
    put_csv(d/'calibration.csv',r);put_csv(d/'loo.csv',details);put_csv(d/'grid.csv.gz',arms)
    return dict(cells=10,grids=len(r),logical=lock['n'],aliases=lock['aliases'],actual=lock['n']-lock['aliases'],G_boundary=sum(x['k_edge']or x['v_edge']for x in r))
if __name__=='__main__':
    out=D/sys.argv[1];out.mkdir(parents=True)
    if len(sys.argv)>2:
        data=cal(out)
    else:data=dict(resources=resources(out),archive=charges(out))
    save(out/'summary.json',data);print(data)
