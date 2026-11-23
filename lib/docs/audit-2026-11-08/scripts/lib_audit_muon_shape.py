"""Read-only muon shape audit; derived features and diagnostic regressors only.
No trained network/checkpoint or repository source is changed.
"""
import os,sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,pearsonr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score,mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path('/home/user/tamas/models/lib')
raw=pd.read_pickle('/tmp/lib_audit_muon_combined.pkl')
slots=pd.read_pickle('/tmp/lib_audit_muon_slots.pkl')
shared=np.flatnonzero(raw.particle_origin.to_numpy()=='A+B')
cache=np.load(ROOT/'cache/shared_hits_08007cd9b6156ff5.npz')
assert len(shared)==len(cache['e_a'])==6653
energy=raw.energy.to_numpy().copy()
assert np.allclose(energy[shared],cache['e_a']+cache['e_b'],rtol=0,atol=5e-9)
energy[shared]=cache['e_b']
energy=np.r_[energy,cache['e_a']].astype(np.float32).astype(np.float64)
rowids=np.r_[np.arange(len(raw)),shared]
pkey=np.r_[raw.event_number.to_numpy()*2+(raw.particle_origin.to_numpy()!='A'),raw.event_number.to_numpy()[shared]*2]
keys,inv=np.unique(pkey,return_inverse=True);n=len(keys)
E=np.bincount(inv,weights=energy,minlength=n);safe=np.maximum(E,1e-30)
emax=np.zeros(n);np.maximum.at(emax,inv,energy)
f=pd.DataFrame({'event_number':keys//2,'role':np.where(keys%2,'B','A'),'E_sum':E,'n_hits':np.bincount(inv,minlength=n),'max_hit_frac':emax/safe})
trace={}
for frame in ['trans','local']:
 xyz=[raw[c+'_'+frame].to_numpy(np.float64)[rowids] for c in 'xyz']
 centers=[np.bincount(inv,weights=energy*v,minlength=n)/safe for v in xyz]
 d=[v-c[inv] for v,c in zip(xyz,centers)]
 cov=np.empty((n,3,3),dtype=np.float64)
 for i in range(3):
  for j in range(i,3):cov[:,i,j]=cov[:,j,i]=np.bincount(inv,weights=energy*d[i]*d[j],minlength=n)/safe
 f['rms_r_'+frame]=np.sqrt(np.maximum(cov[:,0,0]+cov[:,1,1],0))
 f['rms_z_'+frame]=np.sqrt(np.maximum(cov[:,2,2],0))
 trace[frame]=np.trace(cov,axis1=1,axis2=2)
 if frame=='trans':
  ev=np.maximum(np.linalg.eigvalsh(cov),0)
  f['pca_width']=np.sqrt(ev[:,:2].sum(axis=1))
  f['pca_length']=np.sqrt(ev[:,2])
  f['pca_minor']=np.sqrt(ev[:,0]);f['pca_mid']=np.sqrt(ev[:,1])
  f['pca_ratio']=f['pca_width']/np.maximum(f['pca_length'],1e-12)
f=f.merge(slots,on=['event_number','role'],validate='one_to_one')
# First source occurrence, without choosing on truth, errors or target performance.
f=f.sort_values(['source_event','event_number','role']).reset_index(drop=True)
u=f.drop_duplicates('source_event').copy().reset_index(drop=True)
assert not set(u.loc[u.val,'source_event'])&set(u.loc[~u.val,'source_event'])
features=['E_sum','n_hits','max_hit_frac','rms_r_trans','rms_z_trans','rms_r_local','rms_z_local','pca_width','pca_length','pca_minor','pca_mid','pca_ratio']
result={'counts':{'n_particle_slots':len(f),'n_unique_source':len(u),'n_train_unique':int((~u.val).sum()),'n_val_unique':int(u.val.sum()),'n_shared_original_rows':len(shared)},'feature_correlations_to_p':{},'diagnostic_regressors':{},'shape_by_momentum':{},'trace_consistency':{},'limitations':['The local frame uses the true incident angle (oracle geometry).','Shape-predictive power does not establish a multiple-scattering mechanism: detector response, relative hit timing, selection and voxelization can contribute.','Diagnostic regressors are trained on raw point-cloud summary features, unlike the voxel network.','All results below use unique source showers, with the original grouped train/validation split.','Full physical hit coordinates are used; no voxel clipping is applied to the derived RMS features, matching distill/features.py.']}
for sel,name in [(np.ones(len(u),bool),'all_unique'),(u.val.to_numpy(),'val_unique')]:
 result['feature_correlations_to_p'][name]={c:{'pearson':float(pearsonr(u.loc[sel,'p'],u.loc[sel,c]).statistic),'spearman':float(spearmanr(u.loc[sel,'p'],u.loc[sel,c]).statistic)} for c in features}
sets={
 'E_nhits':['E_sum','n_hits'],
 'E_nhits_concentration':['E_sum','n_hits','max_hit_frac'],
 'E_nhits_trans_shape':['E_sum','n_hits','rms_r_trans','rms_z_trans'],
 'E_nhits_local_shape':['E_sum','n_hits','rms_r_local','rms_z_local'],
 'E_nhits_pca_shape':['E_sum','n_hits','pca_width','pca_length'],
 'trans_shape_only':['rms_r_trans','rms_z_trans'],
 'local_shape_only':['rms_r_local','rms_z_local'],
 'pca_shape_only':['pca_width','pca_length'],
 'E_nhits_trans_shape_direction':['E_sum','n_hits','rms_r_trans','rms_z_trans','theta'],
 'E_nhits_local_shape_direction':['E_sum','n_hits','rms_r_local','rms_z_local','theta'],
}
tr=~u.val.to_numpy();va=~tr;y=u.p.to_numpy()
def metrics(y,p):
 ok=np.isfinite(y)&np.isfinite(p)
 return {'n':int(ok.sum()),'r2':float(r2_score(y[ok],p[ok])),'mae_GeV':float(mean_absolute_error(y[ok],p[ok])),'bias_GeV':float(np.mean(p[ok]-y[ok]))}
result['train_mean']=metrics(y[va],np.full(va.sum(),y[tr].mean()))
for name,cols in sets.items():
 X=u[cols].to_numpy()
 model=HistGradientBoostingRegressor(max_iter=120,max_depth=3,max_leaf_nodes=8,min_samples_leaf=100,learning_rate=.08,l2_regularization=1,random_state=42)
 model.fit(X[tr],y[tr]);pred=model.predict(X[va])
 linear=make_pipeline(StandardScaler(),Ridge(alpha=1.0))
 linear.fit(X[tr],y[tr]);lp=linear.predict(X[va])
 result['diagnostic_regressors'][name]={'features':cols,'hgb_validation':metrics(y[va],pred),'linear_validation':metrics(y[va],lp)}
 print(name,result['diagnostic_regressors'][name]['hgb_validation'],flush=True)
result['diagnostic_hgb_parameters']=model.get_params()
result['network_unique_validation']={c:metrics(y[va],u.loc[va,f'energy_{c}_pred'].to_numpy()) for c in ['absolute','trans','local']}
for lo,hi in [(0,2),(2,5),(5,10),(10,15),(15,20)]:
 a=u[u.val & u.p.between(lo,hi,inclusive='left')]
 result['shape_by_momentum'][f'{lo}-{hi}GeV']={'n':len(a),'median':{c:float(a[c].median()) for c in features}}
diff=np.abs(trace['local']-trace['trans'])
result['trace_consistency']={'median_abs_mm2':float(np.median(diff)),'max_abs_mm2':float(diff.max()),'fraction_rel_diff_above_1e_6':float(np.mean(diff/np.maximum(trace['trans'],1e-20)>1e-6))}
# Source copies may differ slightly due shared-hit coordinate assignment; disclose magnitude.
spread=f.groupby('source_event')[features].agg(lambda x:float(x.max()-x.min()))
result['reused_source_feature_variation']={'n_reused_sources':int((f.groupby('source_event').size()>1).sum()),'fraction_sources_with_rms_r_local_range_above_0_001_mm':float((spread.rms_r_local>.001).mean()),'rms_r_local_range_max_mm':float(spread.rms_r_local.max()),'E_sum_range_max_GeV':float(spread.E_sum.max())}
u.to_parquet('/tmp/lib_audit_muon_shape_unique.parquet',index=False)
f.to_parquet('/tmp/lib_audit_muon_shape_slots.parquet',index=False)
Path('/tmp/lib_audit_muon_shape.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
print(json.dumps(result,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
