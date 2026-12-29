from base10 import *
from datetime import datetime,timezone
files=['allow10.json','historical10.json','decision_card.zh.md','kit/R10_Goal.md','kit/r10_reference.py','kit/offline_checks.json','freeze10.py','base10.py','init10.py','reg10.py','worker10.py','chain10.py','collect10.py','tests/historical.json']
assert rd('tests/historical.json')==rd('kit/offline_checks.json')
write('protocol.lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),sources={k:digest(k)for k in files},frozen_text=Path('kit/R10_Goal.md').read_text('utf8'),
   coverage='CAL12, DEV2 24 first + DEV1 24, no new examples',menu='lex K,V 1..5 exact, signed, 2nd best; K-favored sensitivity',rates=[1.25,1.5],RTN=[1.5,2],T3=dict(grid=9,cuts=[1/3,2/3],dead=1.e-4),
   statistics=dict(K=4,seed=6122811,B=50000,zero=1.e-10,I=5,H='BE closed, H>0, Ca>0, IP nearer',L=2,P_U=1),numerical=[1e-9,1e-5,1e-4],code='Additional executables bound by launch digests. No scoring before locked predictions and completion.'))
