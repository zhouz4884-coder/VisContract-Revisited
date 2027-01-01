import hashlib,json,time,os,sys,platform
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
ROOT=Path(__file__).resolve().parents[1]
S={'Q':'Qwen2.5-VL-7B-Instruct','E':'Gemma-4-E4B-it'}
STEPS=[
 ['dev','text','predict'],['xfer','text','predict'],['xfer','reword','predict'],['xfer','image','predict'],
 ['dev','text','core'],['xfer','text','core'],['xfer','image','core'],['xfer','reword','core'],
 ['dev','askp','simple'],['dev','askv','simple'],
 ['xfer','image_askp','simple'],['xfer','blank_askp','simple'],['xfer','blank','simple'],['xfer','full','simple'],
 ['dev','repeat','aux',True],['dev','newdigits','aux',True],
 ['dev','pad','style',True],['dev','indent','style',True],
 ['dev','explicit','aux',True]]
CORE=['N','W0','Kswap','Vswap','A','G']
DEEP=['WR10','WR00','Unrel','KVswap','Kfocus','Krest','Kbox','Kother','Kself','Knull','Knorm','Kearly','Kmid','Klate','Restore','Erase','KswapA','KswapG','W0A','W0G','C4in','C4out','Qonly','Konly','QK','Shuffle','Random']
STRONG=['C4','Row','Digit','Wrong']
def rd(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,d):
    with Path(path).open('x',encoding='utf8')as f:json.dump(d,f,allow_nan=False,indent=2,ensure_ascii=False)
def prelist(sp):
    # Only physical rows and box identifiers. No truth imports.
    d=defaultdict(set)
    for x in map(json.loads,Path('input/'+sp+'_inputs.jsonl').read_text().splitlines()):
        a,b=x['focus_rows']
        c=any(i not in (a,b) and p.split()[1]!=v.split()[1]for i,(p,v)in enumerate(zip(x['first'].splitlines(),x['second'].splitlines())))
        d[str((a,b,c))].add(x['parent'])
    assert len(d)==12
    return dict(first=sorted(min(v)for v in d.values()),deep=sorted(k for v in d.values()for k in sorted(v)[:4]),strata={k:sorted(v)for k,v in d.items()})
def freeze():
    os.chdir(ROOT)
    manifest=rd('input/manifest.json')
    assert manifest==rd('protocol/expected_manifest.json')
    for f,r in manifest['files'].items():assert sha('input/'+f)==r['sha256']
    code={str(p):sha(p) for base in ('src','protocol') for p in Path(base).glob('*') if p.is_file()}
    pins=Path('runtime/weights.txt').read_text().splitlines()
    assert len(pins)==21 and sum('safetensors 'in x for x in pins)==0
    assert len([s for s in pins if s.endswith('.safetensors')])==6
    spec=dict(version='R16.F01',created=time.time(),primary='Q/dev/text',reference='0ab98d14d08fcd4ef82080879d81cbb3a4d0a255',
      panels={s:prelist(s)for s in ['cal','dev','xfer']},files=code,inputs=manifest,Q=pins[:13],E=pins[13:],
      main=CORE,extras=STRONG,deep=DEEP,steps=STEPS,steps_conditional=[['dev','bridge','bridge',True]],
      rules=dict(primary_intervals='two-sided 98.333333% each, parent-level resampling, 50000 draws, seed 105611, direction by exclusion of zero',equivalence='H3 and row-C4: two one sided via 90% CI within +/-0.02',noise='matched identity exact; BF16 casts analytic; FP64 identities max 1e-10; same-slot replay; top tie gap <=1e-6',
        bridge='If any full-answer difference between A and N, G and N, or C4 and N is reproducible in baseline DEV Q, run paired depth probes on the 48 fixed blocks on both main backbones; no monotonicity claim at floor.',
        pad='Always include both padding tests, regardless of effect.',
        solo='All DEV single-table questions. Extra explicit-format core on deep even when baseline adequate.',
        vjp='All CAL, first 4 within each of 12 strata on DEV and XFER. Additional unscored N geometry everywhere. Physical two-way gaps only. Both zero-minus-VJP and layout-minus-VJP lower limits over zero (97.5%); replication on E or XFER.',
        xfer='Independent entity pool. Both text versions and mixed six arms; primary prediction replication on ordinary text. Secondary mixed/reword use own CAL controls when reporting prediction.',
        review='Repeat all core panels in fixed quartet order per parent, first each stratum plus any tied, changed or sign-discordant parent. No DEV scoring before all core arms locked.',
        benchmark='P and V separate signal, complete greedy <=8 including normal stop, no cue in main, physical focus, first token and forced choice separate. Full images exploratory only; no two-fixed-Value claim. R15 paired bridge ineligible if only distinct questions without matched choice locations.',
        methods='Predict A,G separately before endpoint execution, gradients at the actual post-o_proj layer output; BF16 matrix outputs plus FP32 projected head deltas then native cast. Weighted two-candidate N based on actual native w. Unrelated K matched in post-RoPE cache norm by writer; audit downstream norm separately.'),
      models={})
    for t in S:
        env=rd('runtime/queue_'+t+'_a/env.json')
        cal=rd('runtime/cal_'+t+'_a.json')
        for j in (1,2,5,6,8,9):
            assert rd(f'runtime/queue_{t}_a/{j}.done')['status']=='ok'
        assert cal['sel']==cal['scores'].index(max(cal['scores']))
        refs={p:sha(p)for p in [f'runtime/cal_{t}_a.json',f'runtime/render_{t}_a.json',f'out/cal1_{t}/cal_text/observations.jsonl',f'out/cal1_{t}/cal_text/predictions.lock.jsonl']}
        for variant in ('text','image','reword'):
            for name in ('predictions.lock.jsonl','observations.jsonl','before.json','core.complete'):
                x=f'out/cal2_{t}/cal_{variant}/{name}'
                refs[x]=sha(x)
        spec['models'][t]=dict(name=S[t],layer=cal['sel'],scores=cal['scores'],env=env,refs=refs,templates=rd('runtime/render_'+t+'_a.json'))
    from cal_validate import run
    spec['calibration']=run()
    spec['rules'].update(bridge_arms=['N','one','two','cut','mirror','wrong','reopen','A','G','restore_mean','restore_diff','restore_all','wrong_query','format_direct','format_two'],
        version_note='a was a preflight snapshot before cross-shape corrections. b uses all full-size native QK products. No DEV inference preceded b.',
        scope='Finite synthetic development; only aggregate results and reproducible code are approved for publication by the study owner.',
        images='XFER image, original language suffix, W0 blocks all image-related tokens regardless of visibility inside vision stage. Full image is native broadening only. Question-level and mask lengths from templates.',
        boundary='No natural or independent test claims.',calibration='cal2/{text,image,reword}, same modality and template as evaluations. cal1 single-table only.',
        recheck='Matched quartet replay of all six core endpoints in each main panel; no outcome-based downsampling.')
    spec['external']=dict(name='Llama-3.1-8B-Instruct',loader='loader_L.py',renderer_sha=sha('runtime/render_L_a.json'),scope='Same full text controls and prediction, DEV, XFER ordinary and reword. CAL picks its own layer, no visual arms. Independent external backbone, no effect-based selection.')
    spec['version']='R16.F01.b'
    spec['created']=time.time()
    Path('formal').mkdir(exist_ok=True)
    write('formal/lock.json',spec)
    print(sha('formal/lock.json'),flush=True)
if __name__=='__main__':freeze()
