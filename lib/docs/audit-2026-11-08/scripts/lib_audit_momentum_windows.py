"""Reproduce README p0 +/- 1 windows from previously extracted audit caches."""
from pathlib import Path
import json
import pandas as pd
result={}
for particle in ['muon','electron','pion']:
    if particle=='muon':
        data=pd.read_pickle('/tmp/lib_audit_muon_slots.pkl');target='p'
    elif particle=='electron':
        data=pd.read_parquet('/tmp/lib_audit_electron_particles.parquet');target='true_p'
    else:
        data=pd.read_csv('/tmp/lib_audit_pion_particles.csv');target='truth_p'
    role='role' if particle=='muon' else ('particle_origin' if particle=='electron' else 'side')
    assert not data.duplicated(['event_number',role]).any()
    result[particle]={}
    for center in [5,10,15]:
        sample=data[(data[target]-center).abs()<=1].dropna(subset=['energy_absolute_pred'])
        error=sample.energy_absolute_pred-sample[target]
        result[particle][str(center)]={'n':len(sample),'mae':float(error.abs().mean()),'bias':float(error.mean())}
Path('/tmp/lib_audit_momentum_windows.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
