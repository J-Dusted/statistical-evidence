from pathlib import Path
from tempfile import TemporaryDirectory
from audit import read,dump
from scipy.stats import linregress
import csv,sys,subprocess,math,sqlite3
from contextlib import closing
base=Path(__file__).parent.resolve()
with TemporaryDirectory() as t:
    w=Path(t)
    cfg=dict(case_id='demo',csv='sample.csv',value='y',unit='mm',group='arm',numeric=['x'],
        model=dict(id='id',basis='Synthetic independent observations',predictors=['x'],independent=True),
        analysis=dict(id='id',design='independent',order=['A','B','C'],basis='Synthetic groups',method='mean'),
        plots=True,db='input.sqlite',queries={'mirror':'SELECT id,arm,x,y FROM measurements'})
    rows=[(str(i),'ABC'[i%3],i if i!=7 else None,2*i+(-1)**i) for i in range(18)]
    rows.append(('18','A',18,None))
    with (w/'sample.csv').open('w',newline='') as f:
        a=csv.writer(f)
        a.writerow(['id','arm','x','y'])
        a.writerows(rows)
    with closing(sqlite3.connect(w/'input.sqlite')) as con:
        con.execute('CREATE TABLE measurements(id TEXT,arm TEXT,x REAL,y REAL)')
        con.executemany('INSERT INTO measurements VALUES(?,?,?,?)',rows)
        con.commit()
    dump(w/'plan.json',cfg)
    def call(script,*args):
        r=subprocess.run([sys.executable,str(base/script),*args],capture_output=True,cwd=w)
        if r.returncode:
            print(r.stdout.decode(errors='replace'),r.stderr.decode(errors='replace'))
            for f in (w/'run').glob('*.log'):print(f.name,f.read_text(errors='replace')[-550:])
        r.check_returncode()
    if (base/'pipeline.py').exists():
        call('pipeline.py','plan.json','run')
        assert not any(read(w/'run/manifest.json')['steps'].values())
    else:
        call('audit.py','plan.json','run')
        for script in ['infer.py','model.py','plots.py']:call(script,'run')
    m=read(w/'run/model.json')
    assert [m[k] for k in ('raw','clean','used')]==[19,18,17]
    b=m['coefficients'][1]
    expected=linregress(*zip(*[(x,y) for _,_,x,y in rows if x!=None and y!=None]))
    assert math.isclose(b['beta'],expected.slope) and math.isclose(b['classical']['se'],expected.stderr)
    files=read(w/'run/plots.json')['files']
    assert len(files)==6 and files['observations.png']['n']==18 and files['model_check.png']['n']==17
    print('PASS SQLite, 19 raw -> 18 group -> 17 regression, slope',b['beta'],'SE',expected.stderr,'6 graphics files')
