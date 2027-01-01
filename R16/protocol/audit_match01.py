"""Aggregate reanalysis, not a new model run. Reads the seven published TextMatch01 summaries only."""
from pathlib import Path
import hashlib, json, sys

SHA='0ab98d14d08fcd4ef82080879d81cbb3a4d0a255'
PINS={
'cross':'6781a714e7b8d9487ea27d5c2c24bd814186530da34485fd8410e31ebe9f71c4',
'matching':'317da2af7cf8250b86b3c08f71acc9bc94d40b118e20efe9dd3cd213f986bcf1',
'natural':'dbf69144f02cc98844df8639e9be1a55490a0814117e4a74ea6573e7c109ea28',
'patch':'56fb007acb671950c97e24783e194b85c87a1e02cee17f922945dc940394e1c6',
'symbols':'1f4090d9e7d69193bad5c61cc9cb563892f47d7b5c97a073c71d5f4b2d8f8aa0',
'template':'27974d8af9bc72dba2221d7abd90a1caed4728c361776041789570e9298663dc',
'transfer':'b0bf6148b02171e0aa40c5c4d1ade7b795f04cd599fdc944c0633a5eaf632d8f'}
def audit(root):
    data={}
    for n,h in PINS.items():
        content=(root/(n+'.json')).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(content).hexdigest()!=h:
            raise ValueError('unexpected summary version: '+n)
        data[n]=json.loads(content)
    ordinary=data['matching']['ordinary']['same_prefix']
    result=dict(commit=SHA,description='Descriptive. No joint sampling intervals from aggregate counts.',
                separated_fraction_among_incomplete=ordinary['separated']/(ordinary['n']-ordinary['raw_all']))
    for kind in ('1234','KMRT'):
        clean={}
        for mode in ('causal','split'):
            x=data['symbols'][kind+'_'+mode]
            n=x['matching']['n']*4
            a=x['matching']['raw']-x['symbol_when_conflict']
            b=x['symbol_when_conflict']
            assert n==384 and x['conflicts']==288
            clean[mode]=dict(agree_correct_of96=a,conflict_correct_of288=b,
                 conflict_row_of288=x['row_when_conflict'],
                 conflict_other_of288=288-b-x['row_when_conflict'])
        a,c=clean['causal'],clean['split']
        delta0=(a['agree_correct_of96']-c['agree_correct_of96'])/96
        delta1=(a['conflict_correct_of288']-c['conflict_correct_of288'])/288
        clean.update(write_effect_agree_pp=100*delta0,write_effect_conflict_pp=100*delta1,
                     difference_in_differences_pp=100*(delta1-delta0))
        k=data['cross'][kind]
        clean['original_positive_of96']=k['base']['pair_positive']
        clean['flips_from_positive']={name:k[name]['pair_flip'] for name in ('digit','other','V','id')}
        clean['canonical_digitK_to_donor_of192']=k['digit']['changed_visible_to_donor']
        result[kind]=clean
    tr={}
    for layout,x in data['transfer'].items():
        a,g=x['arms']['base'],x['arms']['center']
        diff=g['exact_stopped']-a['exact_stopped']
        assert diff==g['exact_gain_loss'][0]-g['exact_gain_loss'][1]
        tr[layout]=[a['exact_stopped'],g['exact_stopped'],diff,g['joint_pass_before_after']['held']]
    result['transfer_base_center_diff_held']=tr
    result['aligned_minus_misaligned_pp']=100*(tr['replica_sorted'][2]+tr['replica_together'][2]
        -tr['replica_opposite'][2]-tr['replica_independent'][2])/192
    result['row_vs_current_first_token']=[data['template']['natural'][k]['full'] for k in ('base','row','current')]
    result['change_energy_nonadditive']=data['natural']['arms']['center']['centered_change_fraction']
    for mode in ['patch','patch_fmt']:
        result[mode+'_gamma_choice_valid_top1']={k:[v['matching']['gt'],v['matching']['raw'],v['valid'],v['full']]
           for k,v in data['patch'][mode]['arms'].items() if k in ('two','two_dev','direct','two_wrong','two_mean')}
    return result

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not use python -O')
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
