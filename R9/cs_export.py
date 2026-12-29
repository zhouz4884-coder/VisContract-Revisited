import core9 as c
from pathlib import Path
for k in ['54','45']:
    d=Path('SearchB/c'+k)
    a=c.read(d/'final.json');l=c.read(d/'search.lock.json')
    assert all(a['selected'][k]==v for k,v in l['selected'].items())
    assert all(c.identity(v) in a['actual']for v in a['selected'].values())
    c.write('cs'+k+'.json',a['selected'])
    print(k,len(a['selected']),len(set(c.identity(v)for v in a['selected'].values())))
print('completed')