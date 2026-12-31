"""R14 P1 private blind labelling. Run only on authorized Windows scorer.
The normalization and trace checks reuse the frozen approved scorer, not score guesses.
No raw strings, OCR words, images, row offsets, question IDs or tokens are emitted."""
from stage import *
MODELS='BENMQ'
ARMS={'12':'LLL','LLH':'LLH','21':'21','22':'HHH'}
def start():
    b,g,m,targets,q=bind()
    check(LOCK in file(HERE.parent/'design.lock.json',DESIGN).decode('utf8'))
    anchor=json.loads(file(HERE/'strata.seal.json'))
    check(anchor['design']==DESIGN and anchor['lock']==LOCK and anchor['code']==ocr_lock())
    stratum={(int(r['j']),int(r['turn'])-1):r for r in csv.DictReader(io.StringIO(file(HERE/'strata.csv',anchor['sha']).decode()))}
    check(len(stratum)==96)
    official=m.original()
    with docs(m) as pf:
        gold=m.answers(pf,targets,m.read_rows(),official)
    aliases={(j,t):frozenset(map(text,gold[j][t])) for j,t in stratum}
    check(all(aliases.values()))
    return b,g,m,aliases,q,m.grade_factory(gold,official),stratum

def mask(b,g,m):
    rc=json.loads(file(Z/'main.receipt.json',b['r13_receipt']))
    pre=json.loads(file(Z/'predictions.lock.json',b['r13_predictions']))
    check(rc['predictions']==b['r13_predictions'] and pre['protocol']==b['r13_protocol'])
    file(Z/'protocol.lock.json',b['r13_protocol'])
    check(set(rc['rows'])==set(MODELS))
    check(all(len(x)==48 for x in rc['rows'].values()))
    # Every anonymous ID indexes the unique joint key, independently of its frequency.
    link={};cache={};history={}
    with zipfile.ZipFile(strict(Z/'main_results.private.zip')) as bag:
        for model in MODELS:
            for j in range(48):
                t0=time.perf_counter()
                g.legal(model,j,False)
                meta=rc['rows'][model][str(j)]
                name=meta['file']
                check(name in {f'run{k}/{model}/i{j:02}.json' for k in range(2)})
                raw=bag.read(name)
                check(H(raw)==meta['sha'])
                row=json.loads(raw)
                check(row['model']==model and row['j']==j)
                check(row['features']==pre['models'][model]['features'][str(j)]['sha'])
                check(row['archive']['12'][0]==row['archive']['21'][0])
                first_hash=set()
                for arm,k in ARMS.items():
                    u=row['arms'][k]
                    check(u['tag']==model)
                    m.check_trace(u)
                    c=u['checks']
                    check(not c.get('invalid',0) and c['vision_bias']==0 and c['positions']>0)
                    check(c['calls']==1+sum(t['length'] for t in u['sequence']))
                    if k!='LLH':check(all(u['identical'].values()) and u['kl_diff']<=1e-8)
                    first_hash.add(u['hist'][0])
                    histkey=(j,model,u['first']['text'])
                    check(history.setdefault(histkey,u['hist'][1])==u['hist'][1])
                    for t,v in enumerate(('first','own')):
                        a=text(u[v]['text']);cut=int(not u[v]['eos'])
                        prefix=u['first']['text'] if t else ''
                        anon=(j,t,a,prefix,cut)
                        link[model,j,arm,t]=anon
                        cache[model,j,arm]=u
                check(len(first_hash)==1)
                for arm in ARMS:
                    u=cache[model,j,arm]
                    logmeta=dict(model=model,j=j,arm=arm,seed='greedy',input=H(jd([DESIGN,meta['sha']])),output=H(jd(u)),status='verified',sec=round((time.perf_counter()-t0)/4,6))
                    with (PRIV/'journal.ndjson').open('ab') as journal:journal.write(jd(dict(stage='private_binding',**logmeta))+b'\n')
    check(len(link)==1920 and len(cache)==960)
    # Do not expose the digest of small answers. Only the anonymous rank survives.
    blind=dict(enumerate(sorted(set(link.values()),key=lambda key:H(jd([LOCK,'P1-mask-v1',key]))),1))
    return blind,(link,cache)

def annotation(blind,refs,q,m,stratum):
    grids={};fields={}
    for j in range(48):
        for i,rec in enumerate(loadbox(j)['layouts']):
            grids[j,i]=layout(rec)
            for t in (0,1):
                cell=fields[j,t,i]=grids[j,i].extract(q[j][t])
                check(cell['layer']==stratum[j,t]['layer' if i==0 else 'secondary'])
    def label(code,side,dist):
        j,t,a,prior,cut=blind[code]
        return classify((a,refs[j,t],refs[j,1-t],cut),grids[j,side],fields[j,t,side],dist)
    original={}
    groups=collections.defaultdict(list)
    for code in blind:
        r=label(code,0,m.edits)
        original[code]=r
        groups[r['primary']].append(code)
    # Re-score the sorted first fifth within each label class. Keep original and review.
    selected=set()
    for cat,keys in groups.items(): selected.update(sorted(keys)[:math.ceil(len(keys)/5)])
    rows=[];review=[]
    for code,r in original.items():
        secondary=label(code,1,lev)
        if code in selected:
            check(label(code,0,lev)==r)
            review.append(dict(blind_id=code,primary=r['primary'],distance_agreement=1,review=secondary['primary'],
                               review_ocr_hit=secondary['exact_hit'],review_pair=secondary['pair'],review_target=secondary['target_hit']))
        rows.append(dict(blind_id=code,**r,reviewed=int(code in selected),secondary=secondary['primary'],comp_repeat=secondary['comp']))
    sha=emit(HERE/'blind_labels.csv',rows)
    rev=emit(HERE/'review.csv',review)
    seal=dict(n_labels=len(rows),n_review=len(review),code=H(file(HERE/'blind.py')),strata=H(file(HERE/'strata.seal.json')),
              labels=sha,review=rev,design=DESIGN,lock=LOCK,source='controlled automatic single label plus offline OCR repeat',stage='pre-score-join')
    digest=put(HERE/'blind.seal.json',jd(seal))
    log('labels_sealed',n=len(rows),rechecked=len(review),sha=digest)
    return original

def join(blind,key,rows,grade):
    link,cache=key
    reverse={item:num for num,item in blind.items()}
    out=[]
    for (model,j,arm),u in cache.items():
        score=grade(j,u)
        base=cache[model,j,'12']
        for t in range(2):
            r=reverse[link[model,j,arm,t]]
            anls=score[('first','second')[t]]
            check(rows[r]['correct']==int(anls==100.))
            check(rows[r]['cut']==score['cut'+str(t+1)])
            more=dict(first_text_changed=int(u['first']['text']!=base['first']['text']),
                      first_tokens_changed=int(u['first']['ids']!=base['first']['ids']),
                      history_changed=int(u['hist'][t]!=base['hist'][t]),
                      normalized_changed=int(link[model,j,arm,t][2]!=link[model,j,'12',t][2]))
            check(not more['history_changed'] or (t==1 and more['first_text_changed']))
            out.append(dict(model=model,j=j,turn=t+1,arm=arm,blind_id=r,anls=anls,soft=score['soft'+str(t+1)],**more))
    sh=emit(HERE/'paired.csv',out)
    binding=dict(approval=LOCK,design=DESIGN,tables=H(file(HERE/'blind.seal.json')),pairs=sh,n=len(out),
                 pages=48,models=5,arms=4,turns=2,verified_raw_page_receipts=240,verified_generation_traces=960,
                 n_questions=96,independent_access=0,reserve_access=0,review_source='automatic',
                 archive_selector='only digest-verified named entries from R13 main receipt plus authorized DEV48 offsets',
                 privately_reviewed_images_by_human=0,source_hashes={s:H(file(HERE/s)) for s in ('stage.py','field_rules.py','win_ocr.ps1','blind.py')})
    put(HERE/'p1.binding.json',jd(binding))
    log('paired',status='done',n=len(out),sha=sh)
def run():
    log('blind_open',code=H(file(HERE/'blind.py')))
    b,g,m,refs,q,grade,stratum=start()
    blind,key=mask(b,g,m)
    rows=annotation(blind,refs,q,m,stratum)
    join(blind,key,rows,grade)
if __name__=='__main__':
    try:run()
    except Exception:
        failure('blind');sys.exit(1)

