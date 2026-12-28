"""Latency is a wall-clock measurement. Unique packed bytes are an address calculation, NOT HBM counters."""
import sys,json,pandas as pd,numpy as np,hashlib
from pathlib import Path
def main(p):
    d=json.loads(p.read_bytes());names=[];base=[]
    for e in d['items']:
        for arm in e['arms']:
            for j,z in enumerate(arm['runs']):
                steps=len(z['ids'])+int(z['eos'])
                assert steps in range(1,25)
                base.append(dict(key=e['key'],tag=arm['tag'],repeat=j,ttft=z['ttft'],ms=z['total'],toks=steps,
                            original_steps=z['steps'],peak_increment=z['extra']/1048576,peak=z['peak']/1048576,
                            logical=z['logical'],file=z['page']/1048576,file_frac=z['page']/arm['ref_bytes'],
                            address=(z['content_KV_vis']+z['content_KV_nonvis'])/1048576,load=arm['load_ms']))
    df=pd.DataFrame(base)
    out=Path(__file__).parent/'结果'
    tag=p.name.split('_')[0]
    df.to_csv(out/(tag+'_timings.csv'),index=False)
    paired=df.groupby(['key','tag']).median(numeric_only=True).reset_index()
    summary=paired.groupby('tag')[['ttft','ms','peak_increment','peak','logical','file','address','load']].median()
    print(summary.round(3).to_string())
    rel={}
    for a,b in [('m1-route','m1-all'),('m1-route','two64-all'),('twelve-route','twelve-all'),('twelve-all','full-all'),('m1-bounded','m1-all'),('m1-bounded','m1-route'),('twelve-bounded','twelve-route')]:
        if a not in set(paired.tag) or b not in set(paired.tag):continue
        aa=paired[paired.tag==a].set_index('key')
        bb=paired[paired.tag==b].set_index('key')
        same=aa.toks==bb.toks
        def pairs(k,m):return 100*float(np.median(aa.loc[m,k]/bb.loc[m,k]-1))
        rel[a+'_vs_'+b]=dict(same_length=int(same.sum()),total_pct=pairs('ms',slice(None)),same_length_ms_pct=pairs('ms',same),
                            ttft_pct=pairs('ttft',slice(None)),address_pct=pairs('address',slice(None)))
    record=dict(raw_sha=hashlib.sha256(p.read_bytes()).hexdigest(),source=d['env'],paired=rel,
        median=summary.to_dict(orient='index'),n=len(paired.key.unique()),mismatch_steps=int((df.toks!=df.original_steps).sum()))
    (out/(tag+'_cost.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(rel)
if __name__=='__main__':main(Path(sys.argv[1]))
