from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer,StandardScaler
from sklearn.linear_model import Ridge

root=Path('/home/user/tamas/models/lib')
s=pd.read_parquet('/tmp/lib_audit_electron_source.parquet')
f=pd.read_parquet('/tmp/lib_audit_electron_particles.parquet')
r=json.loads(Path('/tmp/lib_audit_electron.json').read_text())
# Per-particle clipping directly on source rows (no shared hits in the four worst cases).
rows=s[s.particle_origin.isin(['A','B'])].copy()
stats=json.loads((root/'scripts/vizualizations_electron/angle_local/metrics.json').read_text())['coordinate_standardization']
clipaxes=np.array([abs((rows[c+'_local'].to_numpy()-stats[c+'_mean'])/stats[c+'_std'])>=3 for c in 'xyz'])
rows['clipped']=clipaxes.any(axis=0)
rows['clipE']=rows.energy*rows.clipped
for i,c in enumerate('xyz'): rows['clip_'+c]=clipaxes[i]
g=rows.groupby(['event_number','particle_origin']).agg(n_rows=('energy','size'),clipped_hits=('clipped','sum'),e=('energy','sum'),clip_e=('clipE','sum'),clip_x=('clip_x','sum'),clip_y=('clip_y','sum'),clip_z=('clip_z','sum'))
g['clipped_hit_fraction']=g.clipped_hits/g.n_rows;g['clipped_energy_fraction']=g.clip_e/g.e
v=f[f.is_val].merge(g.reset_index(),on=['event_number','particle_origin'])
top=v.nlargest(8,'error_mrad')
context=[]
for _,p in top.iterrows():
 a=rows[(rows.event_number==p.event_number)&(rows.particle_origin==p.particle_origin)]
 e=a.energy.to_numpy();co=np.array([a[c+'_local'].to_numpy() for c in 'xyz'])
 d={k:p[k] for k in ['event_number','particle_origin','source_event','theta','true_p','error_mrad','n_rows','clipped_hit_fraction','clipped_energy_fraction','clip_x','clip_y','clip_z']}
 d['local_centroid_mm']=(co@e/e.sum()).tolist();d['local_min_mm']=co.min(axis=1).tolist();d['local_max_mm']=co.max(axis=1).tolist()
 d['angle_absolute_error_mrad']=float(abs(p.angle_absolute_pred-p.angle_absolute_true)*1000)
 d['angle_trans_error_mrad']=float(abs(p.angle_trans_pred-p.angle_trans_true)*1000)
 d['earliest_trans_layer_energy_fraction']=float(a.loc[a.z_trans==a.z_trans.min(),'energy'].sum()/e.sum())
 context.append(d)
r['local_angle_clipping_followup']={'angle_model_coordinate_stats':stats,'top_errors':context,'n_val_export_particles':len(v)}
for name,mask in [('clip_energy_ge_50pct',v.clipped_energy_fraction>=.5),('clip_energy_ge_10pct',v.clipped_energy_fraction>=.1),('clip_energy_lt_1pct',v.clipped_energy_fraction<.01)]:
 a=v[mask]
 r['local_angle_clipping_followup'][name]={'n':len(a),'mae_mrad':float(a.error_mrad.mean()),'median_mrad':float(a.error_mrad.median()),'max_mrad':float(a.error_mrad.max()),'events':a[['event_number','particle_origin','error_mrad']].to_dict('records') if len(a)<20 else None}
bin10=v[v.overlap==10].sort_values('error_mrad',ascending=False)
r['local_angle_clipping_followup']['bin10_top4_abs_error_share']=float(bin10.error_mrad.iloc[:4].sum()/bin10.error_mrad.sum())
r['local_angle_clipping_followup']['bin10_mae_without_top4_mrad']=float(bin10.error_mrad.iloc[4:].mean())

# Uncertainty on held-out residual relation, unique-source resampling.
a=f.drop_duplicates('source_event').copy();a=a[(a.rms_z_trans>0)&a.energy_trans_pred.notna()]
a['log_rms_z']=np.log(a.rms_z_trans);tr=~a.is_val.to_numpy();va=~tr
X=a[['E_sum','theta','max_hit_frac']].to_numpy();res={}
for target in ['true_p','energy_trans_pred','log_rms_z']:
 m=make_pipeline(SplineTransformer(n_knots=7,degree=3),StandardScaler(),Ridge(alpha=2.0));m.fit(X[tr],a.loc[tr,target]);res[target]=a.loc[va,target].to_numpy()-m.predict(X[va])
rng=np.random.default_rng(42)
for target in ['true_p','energy_trans_pred']:
 x=res['log_rms_z'];y=res[target];slopes=[];corr=[]
 for i in range(500):
  take=rng.integers(0,len(x),len(x));xx=x[take];yy=y[take]
  slopes.append(float(xx@yy/(xx@xx)));corr.append(float(np.corrcoef(xx,yy)[0,1]))
 r['conditional_relation']['additive_spline_residual_correlations'][target]['val_unique_source_bootstrap_95pct_slope']=np.quantile(slopes,[.025,.975]).tolist()
 r['conditional_relation']['additive_spline_residual_correlations'][target]['val_unique_source_bootstrap_95pct_pearson']=np.quantile(corr,[.025,.975]).tolist()
# Comparisons of additive true-p controls before and after including log width.
from sklearn.metrics import mean_absolute_error,r2_score
comp={}
for name,cols in [('E_theta_f',['E_sum','theta','max_hit_frac']),('E_theta_f_logwidth',['E_sum','theta','max_hit_frac','log_rms_z'])]:
 xx=a[cols].to_numpy();m=make_pipeline(SplineTransformer(n_knots=7,degree=3),StandardScaler(),Ridge(alpha=2.0));m.fit(xx[tr],a.loc[tr,'true_p']);pred=m.predict(xx[va]);comp[name]={'val_mae':float(mean_absolute_error(a.loc[va,'true_p'],pred)),'val_r2':float(r2_score(a.loc[va,'true_p'],pred))}
r['conditional_relation']['additive_truth_model_comparison']=comp
Path('/tmp/lib_audit_electron.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,default=lambda x:x.item()))
print(json.dumps({'clipping':r['local_angle_clipping_followup'],'conditional':r['conditional_relation']},ensure_ascii=False,indent=2,default=lambda x:x.item()))
