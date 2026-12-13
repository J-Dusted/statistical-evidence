"""Check an evidence folder and a final JSON against explicit top-level keys."""
import sys, json, csv, math, hashlib
from pathlib import Path
from collections import defaultdict
from xml.etree import ElementTree

d,final=map(Path,sys.argv[1:3])
a=json.loads((d/'audit.json').read_text(encoding='utf8'))
cfg=json.loads((d/'plan.json').read_text(encoding='utf-8-sig'))
def check(ok, reason):
    if not ok:
        raise ValueError(reason)
check(hashlib.sha256((d/'raw.csv').read_bytes()).hexdigest()==a['sha256'],'raw hash')
groups=defaultdict(list)
ids=set()
with (d/'clean.csv').open(encoding='utf8',newline='') as f:
    for row in csv.DictReader(f):
        i=int(row['__record'])
        check(1<=i<=a['raw_n'] and i not in ids,'lineage')
        ids.add(i)
        groups[row[cfg['group']] if cfg.get('group') else 'all'].append(float(row[cfg['value']]))
check(len(ids)==a['eligible_n'] and groups.keys()==a['groups'].keys(),'cohort')
for g,x in groups.items():
    s=a['groups'][g]
    check(len(x)==s['n'] and math.isclose(math.fsum(x)/len(x),s['mean'],abs_tol=1e-12),g)
ElementTree.parse(d/'distribution.svg')
def unique(pairs):
    check(len(dict(pairs))==len(pairs),'duplicate JSON key')
    return dict(pairs)
def reject(c):
    raise ValueError(c)
r=json.loads(final.read_text(encoding='utf8'),object_pairs_hook=unique,parse_constant=reject)
check(r['case_id']==a['case_id'],'case_id mismatch')
check(set(sys.argv[3:])<=r.keys(),str(set(sys.argv[3:])-r.keys()))
print('Verified raw hash, IDs, group n/means, SVG syntax, case ID and supplied keys.')
if (d/'failure.json').exists() or a.get('mirror',{}).get('unmatched'):
    print('WARNING: incomplete run or unmatched source records. Explain explicitly.')
