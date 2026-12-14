"""Comparisons of continuous measurements. Use after audit.py."""
import csv, sys, math, shutil, warnings
from pathlib import Path
from itertools import combinations
from collections import defaultdict
from audit import read, dump, table, describe

def require(ok,why):
    if not ok:
        raise ValueError(why)

def holm(ps):
    order=sorted(range(len(ps)),key=ps.__getitem__)
    out=[None]*len(ps)
    prev=0
    for j,i in enumerate(order):
        prev=max(prev,min(1.,(len(ps)-j)*ps[i]))
        out[i]=prev
    return out

def analyze(d):
    import numpy as np
    import scipy
    from scipy import stats as st
    c=read(d/'plan.json')
    a=read(d/'audit.json')
    spec=c['analysis']
    design=spec['design']
    method=spec['method']
    paired=design=='paired'
    alpha=float(spec.get('alpha',.05))
    names=spec['order']
    require(design in ('independent','paired') and method in ('mean','rank'),'design or method')
    require(c['unit'].strip() and spec['basis'].strip(),'resolve units and design rationale')
    require(0<alpha<1 and len(set(names))==len(names)>=2,'invalid alpha or group order')
    require(not paired or len(names)==2,'use repeated measures model')
    require(set(names)==set(a['groups']),'check missing or extra groups')
    blocks=defaultdict(dict)
    with (d/'clean.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            g=r[c['group']]
            k=r[spec['id']] if spec.get('id') else r['__record']
            require(k and k not in blocks[g],'missing or duplicate unit within arm')
            blocks[g][k]=(float(r[c['value']]),r['__record'])
    require(set(blocks)==set(names) and sum(map(len,blocks.values()))==a['eligible_n'],'cohort mismatch')
    if paired:
        require(spec.get('id'),'need paired id')
        matched=sorted(set.intersection(*(set(b) for b in blocks.values())))
        keys={g:matched for g in names}
    else:
        keys={g:list(blocks[g]) for g in names}
        require(len(set().union(*map(set,keys.values())))==a['eligible_n'],'unit occurs across independent groups')
    table(d/'membership.csv',['group','unit','record','used'],
          ((g,k,r,int(k in keys[g])) for g in names for k,(v,r) in blocks[g].items()))
    data={g:np.array([blocks[g][k][0] for k in keys[g]]) for g in names}
    def desc(x):
        return describe(x.tolist())
    result=dict(case_id=c['case_id'],analysis=spec,alpha=alpha,versions=dict(scipy=scipy.__version__,numpy=np.__version__),
                used={g:desc(x) for g,x in data.items()},omitted_after_clean=a['eligible_n']-sum(map(len,data.values())),
                status='descriptive',warnings=[],pairs=[])
    dump(d/'comparison.json',result)
    require(min(map(len,data.values()))>=2,'insufficient units')
    xs=list(data.values())
    samples={'paired difference':xs[1]-xs[0]} if paired else data
    notes=result['warnings']
    diag=result['diagnostics']={}
    for g,x in samples.items():
        require(np.ptp(x)>0,'constant sample or constant differences: inspect '+g)
        if len(x)<10:
            notes.append(g+' small n: weak diagnostics, check distribution and interval stability')
        diag[g]=dict(n=len(x),shapiro=None)
        if 3<=len(x)<=5000:
            w,p=st.shapiro(x)
            diag[g]['shapiro']=dict(W=float(w),p=float(p))
            if p<alpha:
                notes.append(g+' Shapiro signal: inspect tails and sensitivity before interpretation')
    if not paired:
        f,p=st.levene(*xs,center='median')
        result['brown_forsythe']=dict(F=float(f),p=float(p)) if math.isfinite(f) else None
        if not math.isfinite(f) or p<alpha:
            notes.append('variance equality uncertain: inspect scales, avoid pooled inference')
    dump(d/'comparison.json',result)
    k=len(xs)
    if k>2:
        if method=='mean':
            ns=np.array(list(map(len,xs)),float)
            weights=ns/np.array([np.var(x,ddof=1) for x in xs])
            means=np.array([np.mean(x) for x in xs])
            center=np.average(means,weights=weights)
            b=np.sum((1-weights/weights.sum())**2/(ns-1))/(k*k-1)
            F=np.sum(weights*(means-center)**2)/(k-1)/(1+2*(k-2)*b)
            df=1/(3*b)
            result['omnibus']=dict(test='Welch ANOVA',F=float(F),df1=k-1,df2=float(df),p=float(st.f.sf(F,k-1,df)))
        else:
            h,p=st.kruskal(*xs)
            result['omnibus']=dict(test='Kruskal-Wallis',H=float(h),df=k-1,p=float(p))
            if min(map(len,xs))<5:
                notes.append('Kruskal chi-square approximation weak, verify by permutation')
    seed=int(spec.get('seed',4201))
    rng=np.random.default_rng(seed)
    for ref,g in combinations(names,2):
        x,y=data[ref],data[g]
        item=dict(reference=ref,comparison=g,n=[len(x),len(y)])
        if method=='mean':
            delta=float(y.mean()-x.mean())
            # Perturb the independent sampling unit, preserving complete pairs.
            if paired:
                z=y-x
                delta=float(z.mean())
                effects=(z.sum()-z)/(len(z)-1)
                labels=keys[g]
            else:
                effects=np.r_[y.mean()-(x.sum()-x)/(len(x)-1),(y.sum()-y)/(len(y)-1)-x.mean()]
                labels=[arm+':'+key for arm in (ref,g) for key in keys[arm]]
            lo,hi=int(effects.argmin()),int(effects.argmax())
            item['leave_one_out']=dict(min=float(effects[lo]),max=float(effects[hi]),
                omit_at_min=labels[lo],omit_at_max=labels[hi],deletions=len(labels),
                unit='pair' if paired else 'unit',
                crosses_zero=bool(effects.min()<=0<=effects.max()))
            if item['leave_one_out']['crosses_zero']:
                notes.append(g+' vs '+ref+': deleting one sampling unit can change direction or reach zero')
            if paired:
                df=len(z)-1
                se=float(z.std(ddof=1)/math.sqrt(len(z)))
                check=st.ttest_rel(y,x)
                item.update(test='paired t',dz=delta/float(z.std(ddof=1)))
            else:
                u,v=[float(t.var(ddof=1)/len(t)) for t in (x,y)]
                se=math.sqrt(u+v)
                df=(u+v)**2/(u*u/(len(x)-1)+v*v/(len(y)-1))
                check=st.ttest_ind(y,x,equal_var=False)
                item.update(test='Welch t')
            t=delta/se
            p=float(2*st.t.sf(abs(t),df))
            require(math.isclose(p,check.pvalue,rel_tol=1e-7,abs_tol=1e-12),'independent p check failed')
            half=float(st.t.isf(alpha/2,df))*se
            item.update(estimate='mean difference',effect=delta,unit=c['unit'],SE=se,df=df,stat=t,p=p,
                        ci=[delta-half,delta+half],ci_method='t',null=0)
        else:
            # Signed comparison of paired outcomes, or independent probability of superiority.
            if paired:
                z=y-x
                z=z[z!=0]
                require(len(z)>0,'no nonzero differences')
                wins=int(sum(z>0))
                bt=st.binomtest(wins,len(z))
                ci=bt.proportion_ci(confidence_level=1-alpha)
                item.update(test='exact sign',stat=wins,nonzero=len(z),p=float(bt.pvalue),
                            estimate='Pr(comparison > reference | unequal)',effect=wins/len(z),
                            ci=[float(ci.low),float(ci.high)],ci_method='Clopper-Pearson',null=.5)
            else:
                u,p=st.mannwhitneyu(y,x,alternative='two-sided',method='auto')
                def superiority(xx,yy):
                    s=np.sort(xx)
                    return float((np.searchsorted(s,yy,'left')+np.searchsorted(s,yy,'right')).mean()/(2*len(s)))
                effect=superiority(x,y)
                require(math.isclose(effect,u/(len(x)*len(y))),'U orientation')
                boot=[superiority(rng.choice(x,len(x)),rng.choice(y,len(y))) for _ in range(2000)]
                ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist()
                if ci[0]==ci[1]:
                    notes.append(g+' vs '+ref+' bootstrap collapsed, interval unavailable')
                    ci=None
                item.update(test='Mann-Whitney U auto',stat=float(u),p=float(p),null=.5,
                            estimate='Pr(comparison > reference) + half ties',effect=effect,
                            ci=ci,ci_method='percentile bootstrap within arms',seed=seed,B=2000)
        result['pairs'].append(item)
    for r,p in zip(result['pairs'],holm([r['p'] for r in result['pairs']])):
        r.update(p_holm=p,reject_holm=bool(p<alpha))
        if r['ci'] and (r['ci'][0]>r['null'] or r['ci'][1]<r['null']) != (r['p']<alpha):
            notes.append('Check pointwise interval/test mismatch: '+r['comparison']+' vs '+r['reference'])
    result.update(status='computed_review_required',intervals='pointwise two-sided',family='all pairs for this outcome')
    dump(d/'comparison.json',result)
    lines=['# '+c['value'],spec['basis'],f"Two-sided, alpha={alpha}. Pointwise intervals. Holm across {len(result['pairs'])} pairs.",
           f"Raw {a['raw_n']}, cleaned {a['eligible_n']}, omitted after cleaning {result['omitted_after_clean']}. See membership.csv."]
    for contrast in result['pairs']:
        if 'leave_one_out' in contrast:
            v=contrast['leave_one_out']
            lines.append(f"{contrast['comparison']} minus {contrast['reference']}: delete one {v['unit']} at a time, effect range [{v['min']:.6g}, {v['max']:.6g}] {c['unit']}. Sensitivity only, not a confidence interval.")
    if 'omnibus' in result:
        lines.append(str(result['omnibus']))
    for r in result['pairs']:
        lines.append(f"- {r['comparison']} vs {r['reference']} {r['test']} (reference n, comparison n)={r['n']}, "
                     f"{r['estimate']}={r['effect']:.6g} {r.get('unit','')}, CI={r['ci']}, "
                     f"p={r['p']:.6g}, Holm p={r['p_holm']:.6g}, reject={r['reject_holm']}")
        meaning='经校正后有统计证据支持差异' if r['reject_holm'] else '经校正后证据不足，不能推出相等或等效'
        lines.append(meaning+'。区间为单项区间，不能替代全族校正。')
        if method=='mean' and 'threshold' in spec:
            m=float(spec['threshold'])
            require(m>0,'threshold must be a positive absolute difference')
            l,h=r['ci']
            meaning=('区间整体超过正向阈值' if l>m else '区间整体低于负向阈值' if h < -m
                     else '区间完全处于两个阈值之间' if -m<l and h<m else '区间触及或跨越实际意义阈值')
            lines.append(f"{meaning} (±{m:g} {c['unit']})。需核对阈值依据，不作因果推断。")
        else:
            lines.append('尚未在该效应尺度上指定实际意义阈值，不能仅凭显著性判断研究价值。')
    (d/'contrasts.md').write_text('\n\n'.join(lines+notes),encoding='utf8')
    return result

if __name__=='__main__':
    folder=Path(sys.argv[1])
    if (folder/'comparison.json').exists():
        sys.exit('Use a fresh evidence directory')
    shutil.copyfile(__file__,folder/'infer.py')
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            try:
                result=analyze(folder)
                print(result)
            finally:
                dump(folder/'warnings.json',[str(w.message) for w in ws])
    except Exception as err:
        dump(folder/'inference_failure.json',dict(status='partial',type=type(err).__name__,reason=str(err)))
        raise
