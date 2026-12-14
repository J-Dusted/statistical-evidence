"""Synthetic regression fixtures. No case data needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import io,math,csv
from scipy import stats
from audit import dump,run
from infer import analyze,holm

def trial(arms,method='mean',paired=False):
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        spec=dict(order=list(arms),design='paired' if paired else 'independent',method=method,basis='synthetic unit test',id='id')
        dump(d/'plan.json',dict(case_id='fixture',csv='x.csv',unit='mm',value='y',group='arm',analysis=spec))
        with (d/'x.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f)
            w.writerow(['id','arm','y'])
            for g,x in arms.items():
                for i in (reversed(range(len(x))) if g=='B' else range(len(x))):
                    w.writerow([i if paired else g+str(i),g,x[i]])
        with redirect_stdout(io.StringIO()):
            run(d/'plan.json',d)
        return analyze(d)

assert holm([.03,.01,.04])==[.06,.03,.06]
a=dict(A=[1,2,3],B=[3,4,5])
p=trial(a)['pairs'][0]
assert p['leave_one_out']['deletions']==6
assert p['leave_one_out']['min']==1.5 and p['leave_one_out']['max']==2.5
u=trial(dict(A=[1,2,3],B=[1,2,9]),paired=True)['pairs'][0]['leave_one_out']
assert u['deletions']==3 and u['crosses_zero'] and u['min']==0 and u['max']==3
assert p['df']==4 and p['effect']==2 and math.isclose(p['stat'],math.sqrt(6))
assert math.isclose(p['p'],.07048399691021993)
assert p['ci'][0]<0<p['ci'][1]
assert trial(dict(reversed(list(a.items()))))['pairs'][0]['effect']==-2
b=dict(A=[1,2,3,4,5],B=[2,4,6,8])
r=trial(b,paired=True)
assert r['omitted_after_clean']==1 and r['pairs'][0]['effect']==2.5
assert math.isclose(r['pairs'][0]['SE'],math.sqrt(5/12))
assert trial(b,'rank',True)['pairs'][0]['p']==.125
c=dict(A=[1,2,3,4,9],B=[2,2,4,5,6],C=[4,7,9,11,14,15])
r=trial(c)
gold=stats.f_oneway(*c.values(),equal_var=False)
assert math.isclose(gold.pvalue,r['omnibus']['p']) and len(r['pairs'])==3
assert all(x['p_holm']>=x['p'] for x in r['pairs'])
x=trial(a,'rank')['pairs'][0]
assert math.isclose(x['effect'],8.5/9) and x==trial(a,'rank')['pairs'][0]
for bad in (dict(A=[1,1,1],B=[1,2,3]),dict(A=[2],B=[3,4,5])):
    try:
        trial(bad)
        raise AssertionError('should stop')
    except ValueError:
        pass
print('PASS Welch t/CI, reversal, pair alignment, exact sign, Welch ANOVA, Holm, U/ties, repeatability, constant and singleton guards')
