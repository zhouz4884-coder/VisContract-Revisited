"""Clean second pass to a new folder; compare every main result artifact, not timing labels."""
from recompute10 import *
import controls10,independent10,rtn_stats,decide10,chart10
def run(t):
    path=P/t
    metric_run(path)
    g=answers()
    controls10.run(path,g)
    independent10.run(path)
    rtn_stats.finish(path/'rtn',g)
    chart10.points(g,path)
    verdict=decide10.result(path)
    assert verdict==rd('verdict.json')
    source=P/'measurements/final'
    checks={};issues=[]
    for key in ['a23/summary.zh.md','native/summary.zh.md','native/stats.json','native/effects.csv','native/rows.json','a23/effects.csv','a23/stats.json',
            'transfer/b2_gate.json','transfer/b2_summary.csv','transfer/b2_levels.csv','transfer/b2_parents.csv','predict/b3_summary.csv',
            'predict/b3_pairs.csv','predict/b3_value.csv','predict/b3_parents.csv','qwen/averages.csv','qwen/contrasts.csv','qwen/closure.csv','qwen/intervals.csv',
            'rtn/pooled.csv','rtn/controls.csv','controls/metric_checks.csv','controls/cf_numeric.csv','controls/funding_effects.csv','b_quality.csv',
            'b_judgements.csv','recheck/locked_pairs.csv','recheck/values.csv','recheck/q_switch.csv','figure1.png','figure2.png']:
        if key=='controls/metric_checks.csv':continue
        assert (source/key).exists()and (path/key).exists(),key
        a,b=digest(source/key),digest(path/key)
        if a!=b:issues.append(key)
        checks[key]=a
    write(path/'confirmation.json',dict(results=checks,verdict=digest('verdict.json'),mismatches=issues))
    print('checked',len(checks),'mismatches',issues)
    assert not issues
if __name__=='__main__':run(sys.argv[1])