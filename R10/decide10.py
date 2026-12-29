"""Evaluate the commissioned development decision tree without pooling external domains."""
from offline10 import *
import pandas as pd
def result(root):
    r=Path(root);a=rd(r/'a23/stats.json');h=rd(r/'native/stats.json')
    b=rd(r/'transfer/b2_gate.json')
    z=pd.read_csv(r/'predict/b3_summary.csv')
    def point(tag,codec,rate,endpoint,metric):
        sub=z[(z.tag==tag)&(z.codec==codec)&(z.rate==rate)&(z.group=='DEV')&(z.endpoint==endpoint)&(z.metric==metric)]
        assert len(sub)==1
        return sub.iloc[0].to_dict()
    main=lambda k:point('Gemma4models','rot',1.25,k,'mse')
    I=a['decision']['I'];H=h['gate']['BE'];L=b['primary'];pred=main('alpha_minus_U')
    gain=main('alpha_minus_accuracy');Q=point('Q','rot',1.25,'switch_left_to_right','alpha')
    assert all(h['endpoints'][t]['1.25']['native_identified'] for t in 'BE')
    pairs=pd.read_csv(r/'recheck/locked_pairs.csv');test=pairs[(pairs.model=='Q')&(pairs.budget==1.25)]
    assert len(test)==12 and abs(test.IP_value.mean()-Q['value'])<1.e-9
    switched=test[test['switch']]
    # External evidence is a switch between two decisions from the same prelocked proxy.
    # The K-MSE comparison is kept separately. Do not mix up these two comparators.
    shift=dict(locked_distinct=int(len(switched)),n_pairs=12,ids=switched.n.tolist(),paid_task_choices=switched.IP_value.tolist(),gain=Q,
           mse=point('Q','rot',1.25,'alpha_minus_U','mse'),acc_difference=point('Q','rot',1.25,'alpha_minus_accuracy','mse'),
           endpoint='UNRESOLVED',domain='Qwen2.5-VL-7B 1.25, pooled 48 parents, matched IP deployment',
           reason='Use both recorded choices on every pair, including zero when identical. This is the pre-existing switch_left_to_right statistic, not a gain over MSE.')
    gates=dict(I=bool(I['mean']>=5 and I['family_lo']>0),H=bool(H['H_supported']),
       L=bool(L['U']>=2 and L['lo_adj']>0),P_U=bool(pred['value']>=1 and pred['lo_adj']>0),
       alternative_accuracy=bool(gain['lo95']>0),
       external_choice=bool(len(switched)>0 and Q['value']>0 and Q['lo95']>0),
       external_accuracy_replication=bool(shift['acc_difference']['lo95']>0))
    supports_decision=b['controls_pass']
    supports_mechanism=bool(gates['I']and gates['H']and(gates['P_U']or gates['alternative_accuracy'])and gates['external_choice'])
    verdict='GO_DECISION'if supports_decision else'GO_MECHANISM'if supports_mechanism else'KEEP_AS_DIAGNOSTIC'
    assert not supports_decision and supports_mechanism and L['hi_adj']>=2
    return dict(verdict=verdict,scope='旧页开发判决，仅值得独立确认机制。没有启动新样本，也没有证明普遍的分配损失。',
        primary_rate=1.25,source_count=48,CAL=12,seed=6122811,repetitions=50000,family=4,standalone_method=False,
        I=I,H=H,L=L,P_U=pred,tests=gates,G=b['G'],total=b['total'],L_requirements=b['primary_controls'],
        B3_direction_increment_over_mse=gain,external_B3=shift,external_interpretation='第7节第二项的任务选择分支。预先锁定的 LS、IP 两种选择在同一 IP 读法下比较，未把换选指标当成四项主检或跨架构因果证据。',
        limitations=['P_U 为零，主档两种校准下分区风险也没有换选择。','Qwen 该外推仅六个父文档有非零差，双侧符号翻转敏感性 p=0.0625；不支持其机制端点。','RTN 主档同选，3n E2B 是 H 的反向例。','L 的区间包含正负值并且上界超过 2，不能宣称等价或排除有用损失。'],
        next='独立检验冻结的 Qwen 1.25 位任务换选效应，保留全部十二对及零差。',blind_inference=False)
if __name__=='__main__':write(sys.argv[2],result(sys.argv[1]))