"""Token and archive anchors for auditing only, never imported by calibration or deployment."""
from guard12 import *
from design12 import name,rows
def anchor(rec):
 return dict(trajectory=key([rec['first'],rec['own'],rec['hist'],[v['ids']for v in rec['sequence']]]),fixed=rec['sha'][:2],logits=rec['sha'],kl=rec.get('kl64',rec['kl']))
def oldcases(tag,j):
 jobs=dict(B='TestB2',N='TestN',M='TestM',E='TestE',Q='TestQ3')
 def r(k):
    p=f'{k}/i{j:02d}.json';row=rd(fileok(A/p,FROZEN[p]))
    assert row['j']==j and row['src']==W['dev'][j]['src']
    return row
 t=r(jobs[tag]);s=r('Single'+tag);b=devmeta(tag,j)
 assert t['archive']==s['archive']==FROZEN[old(tag)+f'/i{j:02d}.json']
 assert t['history']==s['history']==b['hashes']
 out={}
 for cell,part in t['entries'].items():
    u=part['uniform']['answers'];solo=s['entries'][cell]['A22_single']['answers']
    for row in rows(cell):
        panel=row['panel'];lay=row['layout'];dec=row['decoder'];mask=row['mask'];g=row['group']
        if panel not in ('A','A22')or row['scope']!='GLOBAL':continue
        if dec in ['ORACLE','C','ZERO','IP','CONST12','CONST1']:rule=dec
        elif mask=='00'and dec in ('BF','FIT'):rule='0'
        else:continue
        if panel=='A':
            rec=u[lay][rule];actual=lay
        else:
            actual='A22_'+('K'if lay=='12'else 'V')+g
            if rule in ('C','ZERO')and lay=='21':rec=solo[actual+'/0']
            else:rec=solo[actual+'/'+('0'if rule=='ZERO'else rule)]
        proof=b['archive'][cell]['files'][actual]['IP'if rule=='IP'else '0']
        if lay=='BF':proof=b['archive'][tag+'_rot']['files']['BF']['0']
        out[name(row)]=dict(**anchor(rec),sha=proof['sha'],n=proof['bytes'])
 return out
def compare(items,records):
    mismatches=[];maxkl=0.
    for k,a in items.items():
        x=records[k];z=anchor(x['record'])
        diff=max(abs(d-e)for d,e in zip(z['kl'],a['kl']))
        maxkl=max(maxkl,diff)
        if any(a[v]!=z[v]for v in ['trajectory','fixed','logits'])or x['charge']['sha']!=a['sha']or x['charge']['bytes']!=a['n']or diff>=1.e-8:
            mismatches.append(dict(name=k,same_trajectory=a['trajectory']==z['trajectory'],same_first=a['fixed']==z['fixed'],same_hash=x['charge']['sha']==a['sha'],kl=diff))
    return dict(n=len(items),mismatch=mismatches,maxkl=maxkl)
if __name__=='__main__':
 for t in 'BENMQ':
    bucket=[oldcases(t,j)for j in range(48)]
    print(t,len(bucket),len(bucket[0]),save(D/'history'/('prior'+t+'.json'),bucket),flush=True)
