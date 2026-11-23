import sys
sys.dont_write_bytecode=True
sys.path.insert(0,'/home/user/tamas/models')
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.preprocessing import SplineTransformer,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from lib.common.splits import validation_events

root=Path('/home/user/tamas/models/lib')
src=pd.read_parquet('/tmp/lib_audit_electron_source.parquet')
out=pd.read_parquet('/tmp/lib_audit_electron_output.parquet')
split=validation_events(src,0.2,42)
meta=src.groupby('event_number',sort=True).first()
valid_events=split.index[split]
valrows=src['event_number'].isin(valid_events).to_numpy()
keep=out['particle_origin'].isin(['A','B']).to_numpy()
particles=out.loc[keep].groupby(['event_number','particle_origin'],sort=True).first().reset_index()
particles['source_event']=np.where(particles['particle_origin']=='A',meta.loc[particles['event_number'],'source_event_A'],meta.loc[particles['event_number'],'source_event_B'])
particles['is_val']=split.loc[particles['event_number']].to_numpy()
particles['error_mrad']=1000*np.abs(particles['angle_local_pred']-particles['angle_local_true'])

report={'n_source_rows':len(src),'n_val_events':int(split.sum()),'val_event_bins_before_filter':meta.loc[valid_events,'overlap'].value_counts().sort_index().to_dict(),'val_events_lost_by_AB_filter':sorted(set(valid_events)-set(particles.loc[particles.is_val,'event_number']))}
val=particles[particles.is_val]
report['local_angle_bins']={}
for label,lo,hi in [('0%',0,0),('10%',10,10),('20%',20,20),('30%',30,30),('40–100%',40,100),('all',0,100)]:
 a=val.loc[val.overlap.between(lo,hi)].copy(); e=a.error_mrad.to_numpy(); order=np.argsort(e)[::-1]
 report['local_angle_bins'][label]={'n_events':int(a.event_number.nunique()),'n_particle_slots':len(a),'n_unique_sources':int(a.source_event.nunique()),'mae_mrad':float(e.mean()),'median_mrad':float(np.median(e)),'q95_mrad':float(np.quantile(e,.95)),'q99_mrad':float(np.quantile(e,.99)),'max_mrad':float(e.max()),'n_above_5_mrad':int((e>5).sum()),'n_above_10_mrad':int((e>10).sum()),'largest_error_share_of_total_abs_error':float(e.max()/e.sum()),'mae_excluding_largest_mrad':float(np.delete(e,np.argmax(e)).mean()),'top5':a.iloc[order[:5]][['event_number','particle_origin','source_event','angle_local_true','angle_local_pred','error_mrad']].to_dict('records')}

# Reproduce particle features with the original shared-cell energy correction.
shared=np.flatnonzero(src['particle_origin'].to_numpy()=='A+B')
eorig=src['energy'].to_numpy(np.float64)
matched=[]
for p in (root/'cache').glob('*.npz'):
 c=np.load(p)
 if c['e_a'].shape==(len(shared),) and np.allclose(c['e_a']+c['e_b'],eorig[shared],rtol=0,atol=5e-9): matched.append((p,c['e_a'],c['e_b']))
assert len(matched)==1,(len(shared),matched)
cp,e_a,e_b=matched[0]
report['shared_hit_cache']={'path':str(cp.relative_to(root)),'n_shared_rows':len(shared)}
is_b=src['particle_origin'].to_numpy()!='A'
pkey=src['event_number'].to_numpy(np.int64)*2+is_b
energy=eorig.copy();energy[shared]=e_b
energy=np.r_[energy,e_a].astype(np.float32).astype(np.float64)
rows=np.r_[np.arange(len(src)),shared]
pkey=np.r_[pkey,src['event_number'].to_numpy(np.int64)[shared]*2]
unique,inv=np.unique(pkey,return_inverse=True);n=len(unique)
sum_e=np.bincount(inv,weights=energy,minlength=n);safe=np.maximum(sum_e,1e-30)
emax=np.zeros(n);np.maximum.at(emax,inv,energy)
features=pd.DataFrame({'pkey':unique,'event_number':unique//2,'particle_origin':np.where(unique%2,'B','A'),'E_sum':sum_e,'max_hit_frac':emax/safe,'n_hits':np.bincount(inv,minlength=n)})
for system,suffix in [('absolute',''),('trans','_trans'),('local','_local')]:
 xyz=[src[c+suffix].to_numpy(np.float64)[rows] for c in 'xyz']
 centres=[np.bincount(inv,weights=energy*x,minlength=n)/safe for x in xyz]
 rmsz=np.sqrt(np.maximum(np.bincount(inv,weights=energy*(xyz[2]-centres[2][inv])**2,minlength=n)/safe,0))
 rmsr=np.sqrt(np.maximum(np.bincount(inv,weights=energy*((xyz[0]-centres[0][inv])**2+(xyz[1]-centres[1][inv])**2),minlength=n)/safe,0))
 features['rms_z_'+system]=rmsz;features['rms_r_'+system]=rmsr
 features['centroid_theta_'+system]=np.arctan2(np.hypot(centres[0],centres[1]),centres[2])
features=features.merge(particles.drop(columns=['E_sum'],errors='ignore'),on=['event_number','particle_origin'],how='left')
features['source_event']=np.where(unique%2,meta.loc[unique//2,'source_event_B'],meta.loc[unique//2,'source_event_A'])
features['true_p']=np.where(unique%2,meta.loc[unique//2,'incoming_momentum_B'],meta.loc[unique//2,'incoming_momentum_A'])
features['theta']=np.where(unique%2,meta.loc[unique//2,'incoming_theta_B'],meta.loc[unique//2,'incoming_theta_A'])
features['is_val']=split.loc[unique//2].to_numpy()
features.to_parquet('/tmp/lib_audit_electron_particles.parquet',index=False)
report['outlier_context']=features[features.is_val].nlargest(8,'error_mrad')[['event_number','particle_origin','source_event','true_p','theta','n_hits','E_sum','max_hit_frac','rms_z_local','rms_r_local','error_mrad']].to_dict('records')

# Conditions are observed truth angle and visible energy, rather than an intervention.
f=features.drop_duplicates('source_event').copy()
f=f[(f.rms_z_trans>0)&f['energy_trans_pred'].notna()]
f['log_rms_z']=np.log(f.rms_z_trans)
report['conditional_relation']={'n_unique_sources':len(f),'n_train':int((~f.is_val).sum()),'n_val':int(f.is_val.sum()),'pairwise_spearman':{c:float(spearmanr(f.log_rms_z,f[c]).statistic) for c in ['E_sum','max_hit_frac','theta','true_p','energy_trans_pred']}}
# A common linear conditional specification, coefficients on raw mm/log(mm).
x=np.column_stack([np.ones(len(f)),f.E_sum,f.theta,f.max_hit_frac,f.log_rms_z])
x2=np.column_stack([x, f.E_sum**2,f.theta**2,f.E_sum*f.theta])
for name,xx in [('linear_controls',x),('quadratic_controls',x2)]:
 result={}
 for target in ['true_p','energy_trans_pred']:
  fit=np.linalg.lstsq(xx[~f.is_val],f.loc[~f.is_val,target],rcond=None)[0]
  pred=xx[f.is_val]@fit
  result[target]={'log_rms_z_coefficient_GeV':float(fit[4]),'val_mae_GeV':float(mean_absolute_error(f.loc[f.is_val,target],pred)),'val_r2':float(r2_score(f.loc[f.is_val,target],pred))}
 report['conditional_relation'][name]=result
# Flexible additive controls allow nonlinear calibration without assigning a physical cause.
control=f[['E_sum','theta','max_hit_frac']].to_numpy()
tr=~f.is_val.to_numpy();va=~tr
models={}
for target in ['true_p','energy_trans_pred','log_rms_z']:
 model=make_pipeline(SplineTransformer(n_knots=7,degree=3),StandardScaler(),Ridge(alpha=2.0))
 model.fit(control[tr],f.loc[tr,target]);models[target]=model
resz=f.loc[va,'log_rms_z'].to_numpy()-models['log_rms_z'].predict(control[va])
report['conditional_relation']['additive_spline_residual_correlations']={}
for target in ['true_p','energy_trans_pred']:
 res=f.loc[va,target].to_numpy()-models[target].predict(control[va])
 report['conditional_relation']['additive_spline_residual_correlations'][target]={'pearson':float(pearsonr(resz,res).statistic),'spearman':float(spearmanr(resz,res).statistic),'residual_slope_GeV':float(resz@res/(resz@resz))}
report['conditional_relation']['limitations']='Observational conditional association, not causal partial dependence; controls use truth theta for audit only. Repeated source particles deduplicated; train/val original grouped split. No neural retraining or model changes.'
Path('/tmp/lib_audit_electron.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
