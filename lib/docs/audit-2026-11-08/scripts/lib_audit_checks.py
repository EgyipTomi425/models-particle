"""Additional read-only checks supporting the audit report; output only in /tmp."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path('/home/user/tamas/models/lib')
report={'energy_voxel_sizes_mm':{},'validation_event_counts_after_export_filter':{},'electron_top4_rotation_check':{}}
for p in ['proton','muon','electron','pion']:
 folder=ROOT/'scripts'/('vizualizations' if p=='proton' else 'vizualizations_'+p)
 report['energy_voxel_sizes_mm'][p]={}
 for frame in ['absolute','trans','local']:
  m=json.loads((folder/('energy_'+frame)/'metrics.json').read_text());c=m['config'];s=m['coordinate_standardization']
  report['energy_voxel_sizes_mm'][p][frame]={ax:s[ax+'_std']*2*c['limit']/c['grid_size'] for ax in 'xyz'}
 d=json.loads((folder/'evaluation/overlap_breakdown.json').read_text())['segmentation_absolute']
 counts={k:v for k,v in d.items() if k.startswith('n_events_')}
 report['validation_event_counts_after_export_filter'][p]=dict(counts=counts,total=sum(counts.values()))
e=json.loads(Path('/tmp/lib_audit_electron.json').read_text())
s=pd.read_parquet('/tmp/lib_audit_electron_source.parquet')
for row in e['local_angle_clipping_followup']['top_errors'][:4]:
 a=s[(s.event_number==row['event_number'])&(s.particle_origin==row['particle_origin'])]
 theta=a['incoming_theta_'+row['particle_origin']].to_numpy();phi=a['incoming_phi_'+row['particle_origin']].to_numpy()
 dx,dy,dz=[a[c+'_trans'].to_numpy() for c in 'xyz'];ct,st,cp,sp=np.cos(theta),np.sin(theta),np.cos(phi),np.sin(phi)
 rot=np.column_stack([dx*ct*cp+dy*ct*sp-dz*st,-dx*sp+dy*cp,dx*st*cp+dy*st*sp+dz*ct])
 delta=np.abs(rot-a[['x_local','y_local','z_local']].to_numpy())
 report['electron_top4_rotation_check'][str(row['event_number'])+row['particle_origin']]={'n_hits':len(a),'max_coordinate_discrepancy_mm':float(delta.max())}
 assert delta.max()<1e-5
# Verify the generalized source matcher reproduces the IDs used by the saved fits.
from scipy.spatial import cKDTree
report['source_matching_verification']={}
for p in ['proton','pion']:
 d=pd.read_csv('/tmp/lib_audit_'+p+'_particles.csv');a=pd.read_parquet('/tmp/lib_audit_'+p+'_source_exact.parquet')
 dist,ids=cKDTree(a[['incoming_momentum','incoming_theta']].to_numpy()).query(d[['truth_p','truth_theta']].to_numpy(),k=2)
 assert np.array_equal(d.source_event.to_numpy(),a.event_id.to_numpy()[ids[:,0]])
 report['source_matching_verification'][p]={'same_source_ids':True,'max_distance':float(dist[:,0].max()),'min_second_distance':float(dist[:,1].min())}
Path('/tmp/lib_audit_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
