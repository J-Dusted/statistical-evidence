"""Draw and export the exact rows behind each panel, without resampling."""
from audit import read,dump,table,digest
import csv,sys,shutil
from pathlib import Path
def render(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    def readrows(key):
        with (d/key).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
    c=read(d/'plan.json')
    a=read(d/'audit.json')
    if (d/'failure.json').exists() or a.get('mirror',{}).get('unmatched'):raise ValueError('resolve source uncertainty')
    color='#156675'
    accent='#bc4d29'
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
        'font.size':10,'axes.labelsize':10,'axes.titlelocation':'left','axes.titleweight':'bold'})
    if c.get('plot_font'):plt.rcParams['font.family']=c['plot_font']
    label=c['value']+' ('+c['unit']+')'
    files={}
    def save(fig,key,src,n):
        for ext in ['png','svg','pdf']:
            f=d/(key+'.'+ext)
            fig.savefig(f,dpi=c.get('plot_dpi',200),bbox_inches='tight')
            files[f.name]=dict(sha256=digest(f),data=src,data_sha256=digest(d/src),n=n)
        plt.close(fig)
    if (d/'model.json').exists():
        m=read(d/'model.json')
        rows=readrows('diagnostics.csv')
        if m['used']!=len(rows) or digest(d/'clean.csv')!=m['clean_sha256']:raise ValueError('model cohort changed')
        xname=m['model']['predictors'][0]
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for panel,x,y,title in [(ax[0],xname,c['value'],'A   Marginal association'),(ax[1],'fitted','residual','B   Model check')]:
            if y=='residual':panel.axhline(0,color='#46505e',lw=1,ls='--')
            for flag,paint in [('0',color),('1',accent)]:
                r=[o for o in rows if o['review_D_gt_4_n']==flag]
                if r:panel.scatter([float(o[x]) for o in r],[float(o[y]) for o in r],s=17,alpha=.65,c=paint,
                                   label=('Cook D > 4/n' if flag=='1' else 'Other')+f' (n={len(r)})',edgecolor='none')
            panel.set(xlabel=x if y!='residual' else 'Fitted · '+label,ylabel=label if y!='residual' else 'Residual ('+c['unit']+')',title=title)
        ax[1].legend(frameon=False,fontsize=8)
        save(fig,'model_check','diagnostics.csv',len(rows))
    if (d/'comparison.json').exists():
        comp=read(d/'comparison.json')
        if comp['status']!='computed_review_required':raise ValueError('incomplete inference')
        members={r['record']:r for r in readrows('membership.csv') if r['used']=='1'}
        rows=[r for r in readrows('clean.csv') if r['__record'] in members]
        order=comp['analysis']['order']
        if len(rows)!=sum(g['n'] for g in comp['used'].values()):raise ValueError('membership mismatch')
        fig,ax=plt.subplots(figsize=(max(5,1.55*len(order)),4.4),layout='constrained')
        rng=np.random.default_rng(473)
        data=[]
        pairs={}
        for j,group in enumerate(order):
            subset=[r for r in rows if r[c['group']]==group]
            values=[float(r[c['value']]) for r in subset]
            if len(values)!=comp['used'][group]['n'] or not np.isclose(np.mean(values),comp['used'][group]['mean']):raise ValueError('group changed')
            for r,y in zip(subset,values):
                record=r['__record']
                unit=members[record]['unit']
                x=j+1+rng.uniform(-.12,.12)
                data.append([record,unit,group,x,y])
                pairs.setdefault(unit,[]).append((x,y))
            ax.boxplot(values,positions=[j+1],widths=.46,showfliers=False,medianprops={'color':accent,'linewidth':2})
        paired=comp['analysis']['design']=='paired'
        if paired:
            for pair in pairs.values():
                if len(pair)!=2:raise ValueError('orphan')
                ax.plot(*zip(*pair),lw=.65,color='#8295A1',alpha=.45,zorder=0)
        ax.scatter([r[3] for r in data],[r[4] for r in data],s=14,alpha=.5,color=color,edgecolors='none')
        ax.set_xticks(range(1,len(order)+1),[g+'\nn='+str(comp['used'][g]['n']) for g in order])
        ax.set(ylabel=label,title='Matched pairs' if paired else 'Observed groups')
        ax.set_xlabel('All used observations · median, IQR and 1.5 IQR whiskers')
        table(d/'points.csv',['record','unit','arm','plot_x','value'],data)
        save(fig,'observations','points.csv',len(rows))
    if not files:raise ValueError('run model or infer first')
    dump(d/'plots.json',dict(files=files,matplotlib=matplotlib.__version__,jitter_seed=473))
    print('Figure audit',[(k,v['n']) for k,v in files.items() if k.endswith('.png')])
if __name__=='__main__':
    d=Path(sys.argv[1])
    shutil.copyfile(__file__,d/'plots.py')
    render(d)
