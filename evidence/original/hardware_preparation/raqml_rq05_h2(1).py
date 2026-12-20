import argparse, hashlib, json, os
from pathlib import Path

def save(path, obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['check','submit','recover']); p.add_argument('--prepared',default='rq05_prepared_fez'); p.add_argument('--out',default='rq05_h2_fez_evaluation'); p.add_argument('--job-id'); p.add_argument('--confirm-budget',action='store_true'); a=p.parse_args()
    from qiskit import qpy
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    src=Path(a.prepared); out=Path(a.out)
    h1=Path('rq05_h1_fez_calibration')
    cal=json.loads((h1/'summary.json').read_text())
    if cal['status']!='PASS' or cal['job_id']!='REDACTED_CALIBRATION_JOB_ID' or hashlib.sha256((h1/'counts.json').read_bytes()).hexdigest()!=cal['counts_sha256']: raise RuntimeError('H1 integrity failure')
    if out.resolve()==h1.resolve(): raise RuntimeError('Cannot overwrite calibration')
    summary=json.loads((src/'summary.json').read_text()); manifest=json.loads((src/'manifest.json').read_text())
    if summary['status']!='PASS' or summary['backend']!='ibm_fez': raise RuntimeError('Wrong preparation')
    for name,digest in summary['output_hashes'].items():
        if hashlib.sha256((src/name).read_bytes()).hexdigest()!=digest: raise RuntimeError('Hash mismatch: '+name)
    with (src/'circuits.qpy').open('rb') as f: circuits=qpy.load(f)
    if len(circuits)!=96 or [c.name for c in circuits]!=[m['name'] for m in manifest]: raise RuntimeError('Circuit order mismatch')
    service=QiskitRuntimeService(); backend=service.backend('ibm_fez')
    for c in circuits:
        if c.num_clbits!=1 or len(c.cregs)!=1: raise RuntimeError('Unexpected classical register')
        for ins in c.data:
            if ins.operation.name!='barrier' and not backend.target.instruction_supported(operation_name=ins.operation.name,qargs=tuple(c.find_bit(q).index for q in ins.qubits)): raise RuntimeError('Unsupported instruction')
    if a.mode=='check':
        print(json.dumps(dict(status='PASS',mode='CHECK',circuits=96,shots=98304,output_exists=out.exists(),submitted_jobs=0),indent=2)); return
    ledger=out/'job.json'
    if a.mode=='submit':
        if not a.confirm_budget: raise RuntimeError('Explicit budget confirmation required')
        out.mkdir(exist_ok=False,parents=True) # atomic duplicate guard; never remove to retry
        save(ledger,dict(status='SUBMISSION_INTENT',backend='ibm_fez',shots=1024,prepared_hashes=summary['output_hashes']))
        sampler=SamplerV2(mode=backend)
        sampler.options.environment.job_tags=['RAQML-RQ05-H2']
        job=sampler.run(circuits,shots=1024)
        save(ledger,dict(status='SUBMITTED',job_id=job.job_id(),backend='ibm_fez',shots=1024,prepared_hashes=summary['output_hashes']))
        print(json.dumps(json.loads(ledger.read_text()),indent=2)); return
    record=json.loads(ledger.read_text())
    if record['prepared_hashes']!=summary['output_hashes']: raise RuntimeError('Preparation changed')
    jid=record.get('job_id') or a.job_id
    if not jid: raise RuntimeError('Find RAQML-RQ05-H2 in IBM dashboard; recover with --job-id. Never resubmit.')
    if a.job_id and record.get('job_id') and a.job_id!=record['job_id']: raise RuntimeError('Job ID mismatch')
    if jid==cal['job_id']: raise RuntimeError('Cannot reuse calibration job')
    job=service.job(jid)
    if job.backend().name!='ibm_fez' or 'RAQML-RQ05-H2' not in job.tags: raise RuntimeError('Wrong backend or job tag')
    record['job_id']=jid; record['status']=str(job.status()); save(ledger,record)
    if not job.in_final_state() or 'DONE' not in str(job.status()).upper(): print(json.dumps(record,indent=2)); return
    result=job.result()
    if len(result)!=96: raise RuntimeError('Unexpected result count')
    rows=[]
    for c,m,r in zip(circuits,manifest,result):
        counts=getattr(r.data,c.cregs[0].name).get_counts()
        if set(counts)-{'0','1'} or sum(counts.values())!=1024: raise RuntimeError('Unexpected counts')
        rows.append(dict(**m,counts=counts,p0=counts.get('0',0)/1024))
    save(out/'counts.json',rows)
    metrics=job.metrics(); save(out/'metrics.json',json.loads(json.dumps(metrics,default=str)))
    final=dict(calibration_job_id=cal['job_id'],calibration_counts_sha256=cal['counts_sha256'],status='PASS',job_id=jid,backend='ibm_fez',circuits=96,shots=98304,mean_absolute_p0_error=sum(abs(r['p0']-r['ideal_p0']) for r in rows)/96,usage=metrics.get('usage'),counts_sha256=hashlib.sha256((out/'counts.json').read_bytes()).hexdigest())
    save(out/'summary.json',final); print(json.dumps(final,indent=2,default=str))
if __name__=='__main__': main()
