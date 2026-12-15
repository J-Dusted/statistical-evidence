"""Independent-row linear analysis on clean.csv. Put covariates in plan.model."""
from pathlib import Path
import csv, math, json, sys, shutil
from audit import read, dump, table, describe, digest

def fit(d):
    import numpy as np
    import scipy
    from scipy import stats as st
    c=read(d/'plan.json')
    a=read(d/'audit.json')
    if (d/'failure.json').exists() or a.get('mirror',{}).get('unmatched'):
        raise ValueError('resolve audit or mirror failure before inference')
    cfg=c['model']
    y=c['value']
    cols=cfg['predictors']
    names=[y]+cols
    if not cols or len(set(names))!=len(names) or not cfg['basis'].strip():
        raise ValueError('specify a unique numeric outcome, predictors and design rationale')
    if cfg.get('independent') is not True:raise ValueError('requires independent sampling units')
    alpha=float(cfg.get('alpha',.05))
    if not 0<alpha<1:raise ValueError('alpha')
    with (d/'clean.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)!=a['eligible_n']:raise ValueError('cohort size')
    if cfg.get('id'):
        ids=[r[cfg['id']] for r in rows]
        if not all(ids) or len(set(ids))!=len(ids):raise ValueError('missing or repeated unit')
    included=[]
    excluded=[]
    for row in rows:
        absent=[k for k in names if not row[k].strip()]
        if absent:excluded.append([row['__record'],*['|'.join(absent)]])
        else:included.append(row)
    table(d/'omitted.csv',['record','missing_fields'],excluded)
    matrix=np.array([[float(r[v]) for v in names] for r in included])
    n=len(included)
    p=len(cols)+1
    if n<=p+1 or not np.isfinite(matrix).all() or (np.ptp(matrix,axis=0)==0).any():
        raise ValueError('insufficient observations, non-finite or constant column')
    Y=matrix[:,0]
    X=np.column_stack((np.ones(n),matrix[:,1:]))
    b,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
    if rank!=p:raise ValueError('rank deficiency; review design')
    pred=X@b
    e=Y-pred
    df=n-p
    rss=e@e
    tss=np.sum((Y-Y.mean())**2)
    if rss<=np.finfo(float).eps*tss:raise ValueError('near exact fit: check leakage')
    inv=np.linalg.pinv(X)
    h=np.einsum('ij,ji->i',X,inv)
    if max(h)>=1-1e-9:raise ValueError('unit leverage: HC3 undefined')
    V=(inv*(e/(1-h))**2)@inv.T
    se=np.sqrt(np.diag(V))
    classic=np.sqrt(np.diag(inv@inv.T)*rss/df)
    # Independently refit a high-influence deletion and check the algebra.
    cook=e**2/(p*rss/df)*h/(1-h)**2
    delete=b[:,None]-inv*(e/(1-h))
    j=int(cook.argmax())
    refit=np.linalg.lstsq(np.delete(X,j,0),np.delete(Y,j),rcond=None)[0]
    if not np.allclose(refit,delete[:,j],rtol=1e-7,atol=1e-9):raise ValueError('refit mismatch')
    def effect(beta,s):
        if s<=0:raise ValueError('zero SE')
        half=st.t.isf(alpha/2,df)*s
        return dict(se=s,t=beta/s,p=2*st.t.sf(abs(beta/s),df),ci=[beta-half,beta+half])
    coefs=[]
    for i,label in enumerate(['(intercept)']+cols):
        coefs.append(dict(term=label,beta=b[i],HC3_t_approx=effect(b[i],se[i]),
            classical=effect(b[i],classic[i]),deletion_range=[delete[i].min(),delete[i].max()]))
    assoc=[]
    for i,label in enumerate(cols,1):
        x=X[:,i]
        r,pv=st.pearsonr(x,Y)
        rho,pr=st.spearmanr(x,Y)
        ci=None if abs(r)>=1 else np.tanh(np.arctanh(r)+np.array([-1,1])*st.norm.isf(alpha/2)/math.sqrt(n-3)).tolist()
        assoc.append(dict(x=label,n=n,r=r,p=pv,fisher_ci=ci,spearman=rho,spearman_p_asymptotic=pr))
    from infer import holm
    for item,adj in zip(assoc,holm([r['p'] for r in assoc])):item['p_holm_pearson']=adj
    for item,adj in zip(coefs[1:],holm([r['HC3_t_approx']['p'] for r in coefs[1:]])):item['p_holm_HC3']=adj
    table(d/'diagnostics.csv',['record',*names,'fitted','residual','leverage','Cook_D','review_D_gt_4_n'],
        ([r['__record'],*matrix[i],pred[i],e[i],h[i],cook[i],int(cook[i]>4/n)] for i,r in enumerate(included)))
    R=1-rss/tss
    cond=np.linalg.cond((matrix[:,1:]-matrix[:,1:].mean(0))/matrix[:,1:].std(0))
    out=dict(case_id=c['case_id'],status='pending_review',raw=a['raw_n'],clean=a['eligible_n'],used=n,additional_omissions=len(excluded),
             unit=c['unit'],outcome=y,model=cfg,df_resid=df,R2=R,adjusted_R2=1-(1-R)*(n-1)/df,RMSE_in_sample=math.sqrt(rss/n),
             condition_standardized=cond,alpha=alpha,coefficients=coefs,unadjusted_associations=assoc,
             largest_cook_record=included[j]['__record'],verified_deleted_beta=refit.tolist(),
             versions=dict(numpy=np.__version__,scipy=scipy.__version__),clean_sha256=digest(d/'clean.csv'))
    dump(d/'model.json',out)
    lines=[f"# {y} ({c['unit']})",cfg['basis'],f"n {a['raw_n']} → {a['eligible_n']} → {n}, df={df}, R²={R:.5g}, adjusted R²={out['adjusted_R2']:.5g}.",
           f"OLS with intercept, HC3 approximate t, pointwise {(1-alpha)*100:g}% intervals. Holm family excludes intercept.",
           '|Term|Slope|HC3 SE|CI|t|p|Holm p|','|---|---:|---:|---|---:|---:|---:|']
    for item in coefs[1:]:
        t=item['HC3_t_approx']
        lines.append(f"|{item['term']}|{item['beta']:.6g}|{t['se']:.6g}|{t['ci'][0]:.6g} to {t['ci'][1]:.6g}|{t['t']:.5g}|{t['p']:.5g}|{item['p_holm_HC3']:.5g}|")
    lines+=['',f"Inspect record {included[j]['__record']} (largest Cook D). Standardized condition number {cond:.5g}.",
        '斜率表示其他列固定时每增加一个原单位的条件关联。检查残差形态、共同支持、重复单位、遗漏混杂与极端记录。样本内拟合度不能代表外部预测表现。HC3 仍要求独立，不能消除模型偏差。']
    (d/'model.md').write_text('\n'.join(lines),encoding='utf8')
    print('OLS',n,'rows,',df,'df; deletion refit verified')
    return out
if __name__=='__main__':
    d=Path(sys.argv[1])
    if (d/'model.json').exists():raise ValueError('use fresh run')
    shutil.copyfile(__file__,d/'model.py')
    fit(d)
