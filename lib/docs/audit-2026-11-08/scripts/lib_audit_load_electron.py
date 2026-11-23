import json,time,sys
from pathlib import Path
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(4)
base=Path('/home/user/tamas/models/lib')
source=Path('/home/user/data/simulations/regression-electron/electron_standalone_N20000_M0_20GeV_reg_2combined_s1_v3_coords.csv')
coords=['x','y','z','x_trans','y_trans','z_trans','x_local','y_local','z_local']
keys=[f'incoming_{q}_{p}' for p in ['A','B'] for q in ['momentum','theta','phi']]
cols=['event_number','overlap','cellID','energy','particle_origin','source_event_A','source_event_B']+coords+keys
start=time.time()
print('Electron source scan…',flush=True)
df=pd.read_csv(source,usecols=cols,engine='pyarrow')
print('Source rows',len(df),'seconds',time.time()-start,flush=True)
df.to_parquet('/tmp/lib_audit_electron_source.parquet',index=False)
print('Source cache saved',flush=True)
predcols=['event_number','overlap','cellID','particle_origin']
for task in ['angle','energy','segmentation']:
 for frame in ['absolute','trans','local']:
  predcols.extend([f'{task}_{frame}_pred',f'{task}_{frame}_true'])
print('Electron output scan…',flush=True)
out=pd.read_csv(base/'scripts/csv_electron/electron_hits_with_model_outputs.csv',usecols=predcols,engine='pyarrow')
assert len(out)==len(df)
assert (out['event_number'].to_numpy()==df['event_number'].to_numpy()).all()
assert (out['cellID'].to_numpy()==df['cellID'].to_numpy()).all()
assert (out['particle_origin'].to_numpy()==df['particle_origin'].to_numpy()).all()
out.to_parquet('/tmp/lib_audit_electron_output.parquet',index=False)
print('Output cache saved; total seconds',time.time()-start,flush=True)
