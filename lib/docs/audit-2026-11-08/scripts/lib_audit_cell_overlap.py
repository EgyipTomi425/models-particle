from pathlib import Path
import importlib.util,json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(4)
ROOT=Path('/home/user/tamas/models/lib')
spec=importlib.util.spec_from_file_location('audit_splits',ROOT/'common/splits.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result={}
for particle in ['electron','muon']:
 if particle=='electron':
  meta=pd.read_parquet('/tmp/lib_audit_electron_source.parquet');d=meta[['event_number','overlap','cellID','particle_origin']].copy()
 else:
  meta=pd.read_pickle('/tmp/lib_audit_muon_combined.pkl')
  d=pd.read_csv('/home/user/data/simulations/regression-muon/muon_standalone_N20000_M0_20GeV_reg_2combined_s1_v3_coords.csv',usecols=['event_number','overlap','cellID','particle_origin'],engine='pyarrow')
  d.to_parquet('/tmp/lib_audit_muon_cellids.parquet',index=False)
 split=m.validation_events(meta,.2,42)
 a=d[d.particle_origin.isin(['A','A+B'])][['event_number','cellID']].drop_duplicates()
 b=d[d.particle_origin.isin(['B','A+B'])][['event_number','cellID']].drop_duplicates()
 inter=a.merge(b,on=['event_number','cellID'],how='inner')
 n_a=a.groupby('event_number').size();n_b=b.groupby('event_number').size();n_i=inter.groupby('event_number').size()
 events=d.groupby('event_number').overlap.first().to_frame();events['n_A']=n_a;events['n_B']=n_b;events['intersection']=n_i.reindex(events.index,fill_value=0);events['union']=events.n_A+events.n_B-events.intersection;events['iou']=events.intersection/events.union
 # ceil(10 * intersection/union)*10 exactly, avoiding float multiples boundary.
 events['recomputed_overlap']=(((10*events.intersection+events.union-1)//events.union)*10).astype(int)
 events['is_val']=split.loc[events.index]
 events['shared_AB_rows']=d[d.particle_origin=='A+B'].groupby('event_number').size().reindex(events.index,fill_value=0)
 events['duplicate_event_cell_rows']=d.duplicated(['event_number','cellID']).groupby(d.event_number).sum().reindex(events.index,fill_value=0)
 events.to_csv('/tmp/lib_audit_'+particle+'_cell_overlap.csv')
 r={'n_events':len(events),'mismatched_overlap_labels':int((events.overlap!=events.recomputed_overlap).sum()),'n_duplicate_event_cell_rows':int(d.duplicated(['event_number','cellID']).sum()),'n_shared_AB_rows':int((d.particle_origin=='A+B').sum()),'n_shared_cell_memberships':int(events.intersection.sum()),'groups':{}}
 for label,lo,hi in [('all',0,100),('0%',0,0),('10%',10,10),('20%',20,20),('30%',30,30),('40-100%',40,100)]:
  sel=events.is_val&events.overlap.between(lo,hi);x=events[sel]
  r['groups'][label]={'n_val_events':len(x),'mean_cell_iou':float(x.iou.mean()),'max_cell_iou':float(x.iou.max()),'n_events_with_shared_cells':int((x.intersection>0).sum()),'sum_shared_cells':int(x.intersection.sum()),'sum_AB_rows':int(x.shared_AB_rows.sum()),'sum_duplicate_event_cell_rows':int(x.duplicate_event_cell_rows.sum())}
 result[particle]=r
 print(particle,json.dumps(r,indent=2),flush=True)
Path('/tmp/lib_audit_cell_overlap.json').write_text(json.dumps(result,indent=2))
