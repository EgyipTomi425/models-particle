import sys,time
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(4)
part=sys.argv[1];dest=Path('/tmp')/f'lib_audit_{part}_source_exact.parquet'
if dest.exists():
 print('Reusing',dest);sys.exit()
p=Path('/home/user/data/simulations')/f'regression-{part}'/f'{part}_standalone_N100000_M0_20GeV_reg_balanced_s1_v3.csv'
t=time.time();print(part,'reading original source',flush=True)
d=pd.read_csv(p,usecols=['event_number','energy','incoming_momentum','incoming_theta'],engine='pyarrow')
d['energy_f32']=d.energy.to_numpy(np.float32).astype(np.float64)
g=d.groupby('event_number',sort=True).agg(incoming_momentum=('incoming_momentum','first'),incoming_theta=('incoming_theta','first'),total_hit_energy=('energy','sum'),total_hit_energy_f32=('energy_f32','sum'),num_hits=('energy','size')).reset_index().rename(columns={'event_number':'event_id'})
g.to_parquet(dest,index=False)
print(part,'rows',len(d),'source events',len(g),'seconds',time.time()-t,'saved',dest,flush=True)
