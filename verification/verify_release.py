"""Offline verification of declared release files and recorded endpoints, not an experimental rerun."""
import ast
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'evidence'
B=E/'W12_hardware_evidence'
def require(ok,reason):
    if not ok:
        raise ValueError(reason)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):
    return json.loads(path.read_text(encoding='utf-8'))
def rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def key(r):
    return tuple(str(r[k]) for k in ('instance','regime','target','policy','scenario','prior'))
def keyed(rr):
    d={key(r):r for r in rr}
    require(len(d)==len(rr),'Duplicate replay key')
    return d
def close(a,b):
    return abs(float(a)-float(b))<=1e-9

# Validate release bytes before parsing any recorded output. Do not import historical source.
checks=ROOT/'verification/SHA256SUMS.txt'
expected={}
for line in checks.read_text().splitlines():
    sha,name=line.split('  ',1)
    require(name not in expected,'Duplicate digest path')
    p=(ROOT/name).resolve()
    require(p.is_relative_to(ROOT) and p.is_file(),'Missing or unsafe path: '+name)
    require(digest(p)==sha,'Release hash mismatch: '+name)
    expected[name]=sha
projection=load(ROOT/'provenance/PUBLIC_PROJECTION.json')
for r in projection['records']:
    p=ROOT/r['path']
    require(p.stat().st_size==r['bytes'] and digest(p)==r['sha256'],'Projection mismatch: '+r['path'])
actual={p.relative_to(ROOT).as_posix() for p in [*E.rglob('*'),*(ROOT/'provenance').rglob('*')] if p.is_file()}
require(actual<=set(expected),'Undeclared evidence/provenance file')
pins=load(ROOT/'provenance/W14_REPORTED_SHA256.json')
retained={n:d for n,d in pins.items() if (E/n).is_file()}
for name,d in retained.items():
    require(digest(E/name)==d,'Historical pin mismatch: '+name)
omitted=set(pins)-set(retained)
require(omitted=={'original/tabular/RAQML_RQ04_C4_sequential_replay.zip','original/tabular/RAQML_RQ04_C5_joint_shift_replay.zip'},'Unexpected absent pinned file')
# Validate syntax without executing original source.
parsed=0
for p in E.rglob('*.py'):
    ast.parse(p.read_bytes())
    parsed+=1
settings=load(B/'sources/manifest(1).json')
policies=load(B/'sources/policies.json')
require(len(settings)==96 and len(policies)==180,'Invalid manifest dimensions')
by_name={r['name']:r for r in settings}
require(len(by_name)==96,'Duplicate setting')
for fname in ('counts(1).json','counts.json'):
    rr=load(B/'archive'/fname)
    require(len(rr)==96 and {r['name'] for r in rr}==set(by_name),'Counts settings mismatch')
    for r in rr:
        c=r['counts']
        require(set(c)<= {'0','1'} and sum(c.values())==1024,'Shot total mismatch')
        require(math.isclose(r['p0'],c.get('0',0)/1024,abs_tol=1e-15),'Count fraction mismatch')
        require(all(r.get(k)==v for k,v in by_name[r['name']].items()),'Setting metadata disagreement')
replay=keyed(rows(B/'archive/raqml_hardware_replay.csv'))
finite=keyed(rows(B/'archive/raqml_finite_shot.csv'))
joint=keyed(rows(B/'W12_H2_joint_certificates.csv'))
require(len(replay)==2880 and set(replay)==set(finite)==set(joint),'Replay key/count mismatch')
for k,r in joint.items():
    f=finite[k];h=replay[k]
    require(close(r['coverage'],h['coverage']) and close(r['coverage'],f['coverage']),'Coverage disagreement')
    require(close(r['coverage_lower'],f['lower']) and close(r['coverage_upper'],f['upper']),'Stored interval disagreement')
    require(close(r['objective'],h['objective']) and close(r['cost'],h['cost']),'Stored objective/cost disagreement')
    require(r['coverage_certified']==f['certified'],'Recorded certificate flag disagreement')
validation=load(B/'W12_H2_validation.json')
status_counts={k:sum(r[k]=='True' for r in joint.values()) for k in validation['counts']}
require(status_counts==validation['counts'],'Recorded endpoint flag count mismatch')
shortfall=sum(float(r['coverage'])<float(r['target'])-1e-9 for r in joint.values())
require(shortfall==validation['coverage_point_shortfall'],'Point shortfall mismatch')
require(len(rows(E/'original/tabular/baseline_metrics.csv'))==375,'C1 record count mismatch')
require(len(rows(E/'original/tabular/metrics.csv'))==90,'C2 record count mismatch')
reported=load(E/'original/aggregate_records/reported_terminal_fields.json')
require(sum(reported[k]['evaluations'] for k in ('C6','C7','C8'))==55776,'Reported native evaluation total mismatch')
require(reported['C6']['inequality_checks']+reported['C7']['inequality_checks']+reported['C8']['checks']==134880,'Reported native check total mismatch')
print(json.dumps(dict(status='PASS',scope='release integrity and stored endpoint consistency only; no experiment rerun',manifest_files=len(expected),source_derived_files=len(projection['records']),historical_digests_verified=len(retained),historical_digests_withheld=sorted(omitted),source_files_parsed=parsed,hardware_batches=2,circuits_per_batch=96,shots_per_batch=98304,frozen_mixtures=180,matched_replay_rows=len(joint),coverage_point_shortfalls=shortfall,recorded_endpoint_counts=status_counts),indent=2))
