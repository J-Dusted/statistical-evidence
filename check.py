"""Synthetic smoke tests only. Run python check.py."""
import tempfile, sys, sqlite3, subprocess, json
from pathlib import Path
from contextlib import closing

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    src=root/'in.csv'
    src.write_text('lot,y\nA,1\nA,1\nA,2\nA,20\nB,\nB,4\n',encoding='utf8')
    cfg=dict(csv='in.csv',case_id='demo',value='y',group='lot',unit='mm',db='lab.db',
             queries={'mirror':'SELECT lot,y FROM samples'})
    with closing(sqlite3.connect(root/'lab.db')) as c:
        c.executescript("""CREATE TABLE samples(lot TEXT,y REAL);
        INSERT INTO samples VALUES ('A',1),('A',1),('A',2),('A',20),('B',NULL),('B',4);""")
    def test(name,success=True):
        plan=root/'plan.json'
        plan.write_text(json.dumps(cfg),encoding='utf8')
        dest=root/name
        r=subprocess.run([sys.executable,str(Path(__file__).with_name('audit.py')),str(plan),str(dest)],capture_output=True)
        assert (r.returncode==0)==success, r.stderr
        return json.loads((dest/('audit.json' if success else 'failure.json')).read_text(encoding='utf8'))
    a=test('equal')
    assert a['mirror']['unmatched']==0 and a['eligible_n']==5
    assert a['groups']['A']['mean']==6 and a['groups']['B']['sd'] is None
    assert a['events']['group IQR flag']==1 and a['events']['exact duplicate of record']==1
    assert test('repeat')==a
    with closing(sqlite3.connect(root/'lab.db')) as c:
        c.executescript('UPDATE samples SET y=3 WHERE y=2; UPDATE samples SET y=19 WHERE y=20;')
    assert test('shift')['mirror']['unmatched']==4
    cfg['db']='absent.db'
    assert test('missingdb',False)['type']=='FileNotFoundError'
    assert (root/'missingdb'/'audit.json').exists()
    cfg['value']='unknown'
    assert test('field',False)['type']=='KeyError'
    cfg['value']='y'
    src.write_text('lot,y\nA,bad\n',encoding='utf8')
    assert test('invalid',False)['type']=='ValueError'
    src.write_text('lot,y\n',encoding='utf8')
    assert test('empty',False)['type']=='ValueError'
    print('PASS: equal, repeat, shift, missingdb, field, invalid, empty')
