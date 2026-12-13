"""Small-table evidence engine 1.0. Python 3.9+, standard library."""
import sys, json, csv, math, statistics as S, hashlib, shutil, sqlite3
from pathlib import Path
from collections import Counter, defaultdict
from html import escape
from contextlib import closing

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

def table(path, header, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def connect(p):
    return closing(sqlite3.connect(p.resolve().as_uri()+'?mode=ro', uri=True))

def inspect(root):
    for p in sorted(root.rglob('*')):
        if not p.is_file():
            continue
        print(p, p.stat().st_size)
        try:
            if p.suffix.lower() in ('.db','.sqlite','.sqlite3'):
                with connect(p) as db:
                    for name, sql in db.execute("SELECT name,sql FROM sqlite_master WHERE type='table'"):
                        q = '"'+name.replace('"','""')+'"'
                        print(sql, db.execute('SELECT count(*) FROM '+q).fetchone(),
                              db.execute('SELECT * FROM '+q+' LIMIT 2').fetchall())
            elif p.suffix.lower() in ('.csv','.tsv','.txt','.md','.json','.yaml','.sql'):
                with p.open(encoding='utf-8-sig') as f:
                    print(f.read(3000))
        except Exception as e:
            print(type(e).__name__, str(e))

def quant(a, p):
    t = (len(a)-1)*p
    i = int(t)
    return a[i]+(a[math.ceil(t)]-a[i])*(t-i)

def describe(xs):
    a = sorted(xs)
    if not a:
        return dict(n=0)
    return dict(n=len(a), mean=S.mean(a), sd=S.stdev(a) if len(a)>1 else None,
                min=a[0], q1=quant(a,.25), median=S.median(a), q3=quant(a,.75), max=a[-1])

def plot(path, label, stats):
    lo = min(s['min'] for s in stats.values())
    hi = max(s['max'] for s in stats.values())
    def x(v):
        return 220+500*((v-lo)/(hi-lo) if hi>lo else .5)
    h = 104+50*len(stats)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{h}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#163044">',
           f'<text x="18" y="24">{escape(label)} | min — Q1 [median] Q3 — max   • mean</text>']
    for j in range(6 if hi>lo else 1):
        v = lo+(hi-lo)*j/5
        svg.append(f'<path stroke="#dae4eb" d="M{x(v)} 40V{h-38}"/><text x="{x(v)}" y="{h-16}" text-anchor="middle">{v:.5g}</text>')
    for i,(g,s) in enumerate(stats.items()):
        y = 65+i*50
        a,b,m,c,d,u = [x(s[k]) for k in ('min','q1','median','q3','max','mean')]
        svg.extend([f'<text x="12" y="{y+5}">{escape(g)} (n={s["n"]})</text>',
                    f'<path d="M{a} {y}H{d}M{a} {y-6}v12M{d} {y-6}v12" stroke="#124363"/>',
                    f'<rect x="{b}" y="{y-11}" width="{c-b}" height="22" fill="#94d7cd"/>',
                    f'<path d="M{m} {y-13}v26" stroke="#124363" stroke-width="3"/>',
                    f'<circle cx="{u}" cy="{y}" r="4" fill="#b44011"/>',
                    f'<text x="754" y="{y+5}">mean {s["mean"]:.6g}</text>'])
    path.write_text('\n'.join(svg+['</g></svg>']), encoding='utf8')

def run(plan, out):
    cfg = read(plan)
    src = plan.parent/cfg['csv']
    shutil.copyfile(src, out/'raw.csv')
    with (out/'raw.csv').open(encoding=cfg.get('encoding','utf-8-sig'), newline='') as f:
        header,*rows = csv.reader(f,delimiter=cfg.get('sep',','),strict=True)
    if not rows or len(set(header))!=len(header) or any(len(r)!=len(header) for r in rows):
        raise ValueError('empty data, duplicate headers or ragged records')
    target, group = cfg['value'], cfg.get('group')
    key = cfg.get('key',[])
    fields = list(dict.fromkeys([target]+cfg.get('numeric',[])))
    for col in fields+key+([group] if group else []):
        if col not in header:
            raise KeyError(col)
    missing = set(cfg.get('missing',['']))
    profile = {}
    for col,values in zip(header,zip(*rows)):
        profile[col] = dict(missing=sum(v.strip() in missing for v in values), distinct=len(set(values)))
    dump(out/'profile.json',profile)
    seen, keys, events, kept, groups = {},{},[],[],defaultdict(list)
    for i,r in enumerate(rows,1):
        raw = dict(zip(header,r))
        v = {k:t.strip() for k,t in raw.items()}
        reasons = []
        for k,t in v.items():
            if t!=raw[k]:
                events.append([i,k,raw[k],'trim',t])
            if t in missing:
                events.append([i,k,raw[k],'missing',''])
                v[k]=None
                if k in (target,group):
                    reasons.append(k+' missing')
            elif k in fields:
                try:
                    z = float(t)
                    if not math.isfinite(z):
                        raise ValueError()
                    v[k]=z
                except ValueError:
                    events.append([i,k,t,'invalid numeric',''])
                    v[k]=None
                    if k==target:
                        reasons.append('invalid target')
                    continue
                low,high = cfg.get('bounds',{}).get(k,[None,None])
                if (low is not None and z<low) or (high is not None and z>high):
                    events.append([i,k,t,'outside dictionary bounds','review'])
                    if cfg.get('exclude_bounds',False):
                        reasons.append(k+' bounds')
        sig=tuple(r)
        if sig in seen:
            events.append([i,'*',seen[sig],'exact duplicate of record', 'drop' if cfg.get('dedup') else 'retain'])
            if cfg.get('dedup'):
                reasons.append('exact duplicate')
        seen.setdefault(sig,i)
        if key:
            pk=tuple(v[k] for k in key)
            if None in pk or pk in keys:
                events.append([i,str(key),str(pk),'missing/repeated key',keys.get(pk,'review')])
            keys.setdefault(pk,i)
        if reasons:
            events.append([i,'*','','exclude',' | '.join(reasons)])
            continue
        g = str(v[group]) if group else 'all'
        groups[g].append((i,v[target]))
        kept.append([i,*v.values()])
    table(out/'clean.csv',['__record',*header],kept)
    stats = {}
    for g,pairs in sorted(groups.items()):
        s = describe([z for _,z in pairs])
        stats[g]=s
        delta=1.5*(s['q3']-s['q1'])
        s['fences']=[s['q1']-delta,s['q3']+delta]
        central=[]
        for i,z in pairs:
            if not s['fences'][0]<=z<=s['fences'][1]:
                events.append([i,target,z,'group IQR flag','retain'])
            else:
                central.append(z)
        s['without_flags']=describe(central)
    table(out/'events.csv',['record','field','original_or_reference','rule','action_or_detail'],events)
    if not kept:
        raise ValueError('no eligible records, inspect events.csv')
    counts=Counter(e[3] for e in events)
    assert sum(s['n'] for s in stats.values())==len(kept)==len(rows)-counts['exclude']
    summary=dict(case_id=cfg['case_id'],sha256=digest(src),python=sys.version,sqlite=sqlite3.sqlite_version,
                 raw_n=len(rows),eligible_n=len(kept),events=counts,groups=stats,
                 status='descriptive_only',review=['Confirm exclusions, independence, units and contract before release'])
    dump(out/'audit.json',summary)
    label=target+' ('+cfg['unit']+')'
    plot(out/'distribution.svg',label,stats)
    report=[f'# {label} by {group or "cohort"}',f'Eligible {len(kept)} / {len(rows)}. See events.csv for exceptions.',
            'Sample SD, linear quartiles, within-group 1.5 IQR flags retained. Descriptive only.',
            '![distribution](distribution.svg)','', '|group|n|mean|SD|median|Q1|Q3|','|---|---:|---:|---:|---:|---:|---:|']
    for g,s in stats.items():
        report.append('|'+g.replace('|','&#124;')+'|'+'|'.join('NA' if s[k] is None else format(s[k],'.7g') for k in ('n','mean','sd','median','q1','q3'))+'|')
    (out/'summary.md').write_text('\n'.join(report), encoding='utf8')
    if 'db' in cfg:
        dbpath=plan.parent/cfg['db']
        summary['db_sha256']=digest(dbpath)
        with connect(dbpath) as db:
            for name,sql in cfg['queries'].items():
                if not name.isidentifier():
                    raise ValueError(name)
                (out/(name+'.sql')).write_text(sql,encoding='utf8')
                cur=db.execute(sql)
                cols=[x[0] for x in cur.description]
                data=cur.fetchall()
                table(out/('query_'+name+'.csv'),cols,data)
                summary.setdefault('query_rows',{})[name]=len(data)
                if name=='mirror':
                    if len(set(cols))!=len(cols) or not set(cols)<=set(header):
                        raise ValueError('alias mirror columns to CSV names')
                    def signature(r):
                        return tuple(None if x is None or str(x).strip() in missing else
                                     float(x) if k in fields else str(x).strip() for k,x in zip(cols,r))
                    left=Counter(signature([r[header.index(k)] for k in cols]) for r in rows)
                    right=Counter(map(signature,data))
                    diff=[(side,n,*r) for side,c in [('csv',left-right),('db',right-left)] for r,n in c.items()]
                    table(out/'diff.csv',['only_in','multiplicity',*cols],diff)
                    summary['mirror']={'columns':cols,'unmatched':sum(d[1] for d in diff)}
                    if diff:
                        summary['review'].append('Unresolved cross-source differences in diff.csv')
    dump(out/'audit.json',summary)
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='inspect':
        inspect(Path(sys.argv[2]))
    else:
        plan,out=map(Path,sys.argv[1:3])
        out.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(plan,out/'plan.json')
        shutil.copyfile(__file__,out/'audit.py')
        try:
            run(plan,out)
        except Exception as e:
            dump(out/'failure.json',dict(status='failed',type=type(e).__name__,message=str(e)))
            raise
