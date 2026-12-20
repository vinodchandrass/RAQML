"""RQ05.2: read-only frozen-policy audit and IBM circuit preparation; never submits jobs."""
import argparse, hashlib, json, itertools
from pathlib import Path
import numpy as np
import raqml_c7 as c7

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser(); a.add_argument('--c7',default='quantum_native_c7'); a.add_argument('--c8',default='quantum_native_c8'); a.add_argument('--out',default='rq05_prepared'); a.add_argument('--backend',default='ibm_fez'); a=a.parse_args()
    from qiskit import QuantumCircuit, qpy
    from qiskit.quantum_info import Statevector, partial_trace
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService
    import qiskit, qiskit_ibm_runtime
    p7,p8=Path(a.c7),Path(a.c8); files=[p7/'summary.json',p8/'summary.json',p7/'frozen_policies.json',p8/'frozen_policies.json']; s7,s8,f7,f8=[json.loads(p.read_text()) for p in files]
    assert s7['status']==s8['status']=='PASS' and s7['instances']==s8['instances']==12
    assert sha(Path(c7.__file__))==s7['source_sha256']==s8['c7_sha256']
    assert sha(Path(c7.__file__).with_name('raqml_c8.py'))==s8['source_sha256']
    ids=[0,3,6,9]; chosen=[dict(x,source='C7') for x in f7 if x['instance'] in ids and x['policy'] in ('robust_adaptive','robust_fixed_schedule','robust_stop')]+[dict(x,source='C8') for x in f8 if x['instance'] in ids and x['policy'] in ('global','policy_specific')]
    assert len(chosen)==180
    states={i:np.array(next(x['states'] for x in f7 if x['instance']==i)) for i in ids}
    def check(t,d=0):
        if isinstance(t,int): assert t in (0,1,2); return
        assert d<2 and len(t)==3 and t[0] in (0,1,2); check(t[1],d+1); check(t[2],d+1)
    for x in chosen:
        assert abs(sum(w for t,w in x['trees'])-1)<1e-8
        for t,w in x['trees']: assert w>=0; check(t)
    circuits=[]; records=[]
    # Reference and one prespecified held-out channel per family. Prior shifts are evaluated offline.
    scenarios=[('reference','depolarizing',.25,False),('held_dep','depolarizing',.35,False),('held_amp','amplitude',.35,True),('held_phase','phase_flip',.35,True)]
    for i,(name,ch,q,comp),y,basis in itertools.product(ids,scenarios,range(2),range(3)):
        r=c7.environment(states[i],ch,q,.5,comp)[0][y]; x,z,w=r
        rho=np.array([[1+w,x-1j*z],[x+1j*z,1-w]])/2
        eig,u=np.linalg.eigh(rho); assert eig.min()>-1e-10
        # Purification: q0 system, q1 ancilla. Ancilla unmeasured.
        v=(u*np.sqrt(np.maximum(eig,0))).T.reshape(-1); v/=np.linalg.norm(v)
        qc=QuantumCircuit(2,1); qc.initialize(v,[0,1]); assert np.max(np.abs(partial_trace(Statevector.from_instruction(qc.remove_final_measurements(inplace=False)),[1]).data-rho))<1e-9
        if basis==0: qc.h(0)
        elif basis==1: qc.sdg(0); qc.h(0)
        qc.measure(0,0); qc.name=f'i{i}_{name}_y{y}_b{basis}'
        circuits.append(qc); records.append(dict(name=qc.name,instance=i,scenario=name,channel=ch,strength=q,composition=comp,label=y,basis=basis,ideal_p0=float((1+r[basis])/2)))
    service=QiskitRuntimeService(); backend=service.backend(a.backend); pm=generate_preset_pass_manager(backend=backend,optimization_level=2,seed_transpiler=20261219); isa=pm.run(circuits)
    assert len(isa)==96
    for c in isa:
        for ins in c.data:
            if ins.operation.name=='barrier': continue
            assert backend.target.instruction_supported(operation_name=ins.operation.name,qargs=tuple(c.find_bit(q).index for q in ins.qubits)),ins.operation.name
    out=Path(a.out); out.mkdir(exist_ok=False,parents=True)
    with (out/'circuits.qpy').open('wb') as f: qpy.dump(isa,f)
    (out/'manifest.json').write_text(json.dumps(records,indent=2)); (out/'policies.json').write_text(json.dumps(chosen,indent=2))
    summary=dict(status='PASS',mode='PREPARE_ONLY',backend=a.backend,instances=ids,circuits=len(isa),policies=len(chosen),shots_per_batch=96*1024,planned_batches=2,submitted_jobs=0,qiskit=qiskit.__version__,runtime=qiskit_ibm_runtime.__version__,input_hashes={str(p):sha(p) for p in files},output_hashes={n:sha(out/n) for n in ['circuits.qpy','manifest.json','policies.json']},max_depth=max(c.depth() for c in isa))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
