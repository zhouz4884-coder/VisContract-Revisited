"""Verify a published R16 snapshot. No raw prompts or private generations needed."""
from pathlib import Path
import json,hashlib,sys
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256((root/p).read_bytes()).hexdigest()
def read(p):return json.loads((root/p).read_bytes())
assert __debug__
for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
    h,n=line.split('  ',1)
    assert sha(n)==h,n
plan=read('formal/lock.json')
external=read('formal/lock_L.json')
assert external['parent_lock']==sha('formal/lock.json')
for name,h in plan['files'].items():
    if name!='protocol/R16_Goal.zh.md':assert sha(name)==h,name
total=0
for tag in 'QEL':
    seal=read('formal/'+tag+'.sealed')
    assert seal['lock']==sha('formal/lock_L.json'if tag=='L'else'formal/lock.json')
    receipt=read('results/'+tag+'/receipt.json')
    assert receipt['sealed']==seal
    assert len(receipt['sources'])==(3 if tag=='L' else 4)
    for lab,r in receipt['sources'].items():
        assert r['before_outcome'] and r['locked']<r['first_outcome']<=r['last_outcome']<seal['time']
        assert r['predictions']==384
        assert r['replay']['cells']==(1536 if lab=='dev_text' else 768)
        total+=r['replay']['all_arms']
        pred=read('results/'+tag+'/'+lab+'/prediction.json')
        assert r['hashes']['predictions.lock.jsonl'] in pred['sha'].values()
        assert r['hashes']['observations.jsonl'] in pred['sha'].values()
    assert read('formal/'+tag+'_instrument.json')['groups']==96
assert total==82944
print('checksums, lock lineage, timing, replay coverage:',total)
