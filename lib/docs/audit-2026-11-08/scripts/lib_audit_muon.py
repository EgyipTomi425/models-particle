"""Read-only methodological audit. Run from lib; caches only under /tmp.
No neural network is fitted or evaluated. A small direction-only diagnostic
regressor tests nonlinear label dependence on the reconstructed held-out split.
"""
import json, pathlib, sys, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT=pathlib.Path('/home/user/tamas/models/lib')
DATA=pathlib.Path('/home/user/data/simulations/regression-muon')
OUT=pathlib.Path('/tmp/lib_audit_muon.json')
EXPORT=ROOT/'scripts/csv_muon/muon_hits_with_model_outputs.csv'
COMBINED=DATA/'muon_standalone_N20000_M0_20GeV_reg_2combined_s1_v3_coords.csv'
SOURCE=DATA/'muon_standalone_N100000_M0_20GeV_reg_balanced_s1_v3.csv'
meta_cols=['event_number','overlap','source_event_A','source_event_B']+[f'incoming_{q}_{s}' for q in ['momentum','theta','phi'] for s in ['A','B']]
coords=['x','y','z','x_trans','y_trans','z_trans','x_local','y_local','z_local']
p=pathlib.Path('/tmp/lib_audit_muon_combined.pkl')
if p.exists(): raw=pd.read_pickle(p)
else:
 raw=pd.concat(pd.read_csv(COMBINED,usecols=meta_cols+coords+['energy','particle_origin'],chunksize=200000),ignore_index=True);raw.to_pickle(p)
print('combined cached',len(raw),flush=True)
spec=importlib.util.spec_from_file_location('split_audit',ROOT/'common/splits.py'); splitmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(splitmod)
meta=raw[meta_cols].drop_duplicates('event_number').sort_values('event_number').set_index('event_number')
split=splitmod.validation_events(meta.reset_index(),.2,42)
val_ids=set(split[split].index)
p=pathlib.Path('/tmp/lib_audit_muon_source_unique.pkl')
if p.exists(): source=pd.read_pickle(p)
else:
 parts=[];source_nrows=0
 for ch in pd.read_csv(SOURCE,usecols=['event_number','incoming_momentum','incoming_theta','incoming_phi'],chunksize=200000):
  source_nrows+=len(ch);parts.append(ch.drop_duplicates('event_number'))
 source=pd.concat(parts,ignore_index=True).drop_duplicates('event_number').rename(columns={'incoming_momentum':'p','incoming_theta':'theta','incoming_phi':'phi'});source.to_pickle(p)
 pathlib.Path('/tmp/lib_audit_muon_source_rows.txt').write_text(str(source_nrows))
print('source cached',len(source),flush=True)
p=pathlib.Path('/tmp/lib_audit_muon_export_particles.pkl')
predcols=[f'energy_{c}_{k}' for c in ['absolute','trans','local'] for k in ['pred','true']]
exmeta=[c for c in meta_cols if not c.startswith('source_event')]
segcols=[f'segmentation_{c}_true' for c in ['absolute','trans','local']]
if p.exists():
 export_parts=pd.read_pickle(p);emeta=pd.read_pickle('/tmp/lib_audit_muon_export_meta.pkl');counts=pd.read_pickle('/tmp/lib_audit_muon_export_counts.pkl')
else:
 pp=[];mm=[];ss=[];cc=[]
 for ch in pd.read_csv(EXPORT,usecols=exmeta+['particle_origin']+predcols+segcols,chunksize=200000):
  mm.append(ch[exmeta].drop_duplicates('event_number'))
  cc.append(ch.groupby(['event_number','particle_origin']).size())
  ss.append(ch[['event_number','particle_origin']+segcols])
  ch['role']=np.where(ch.particle_origin=='A','A','B')
  pp.append(ch[['event_number','role']+predcols].drop_duplicates(['event_number','role']))
 export_parts=pd.concat(pp,ignore_index=True).drop_duplicates(['event_number','role']);export_parts.to_pickle(p)
 emeta=pd.concat(mm,ignore_index=True).drop_duplicates('event_number').set_index('event_number');emeta.to_pickle('/tmp/lib_audit_muon_export_meta.pkl')
 counts=pd.concat(cc).groupby(level=[0,1]).sum();counts.to_pickle('/tmp/lib_audit_muon_export_counts.pkl')
 st=pd.concat(ss,ignore_index=True)
 np.savez_compressed('/tmp/lib_audit_muon_export_segtruth.npz',**{k:st[k].to_numpy() for k in st.columns})
print('export cached',len(export_parts),flush=True)
esplit=splitmod.validation_events(emeta.reset_index(),.2,42)
slots=pd.concat([pd.DataFrame({'event_number':meta.index,'role':s,'source_event':meta[f'source_event_{s}'].to_numpy(),'p':meta[f'incoming_momentum_{s}'].to_numpy(),'theta':meta[f'incoming_theta_{s}'].to_numpy(),'phi':meta[f'incoming_phi_{s}'].to_numpy(),'overlap':meta.overlap.to_numpy()}) for s in ['A','B']],ignore_index=True)
slots['val']=slots.event_number.isin(val_ids);slots=slots.merge(export_parts,on=['event_number','role'],how='left',validate='one_to_one')
slots.to_pickle('/tmp/lib_audit_muon_slots.pkl')
source['val_used']=source.event_number.isin(slots.loc[slots.val,'source_event']);source['train_used']=source.event_number.isin(slots.loc[~slots.val,'source_event'])
used=source[source.val_used|source.train_used].copy()

def corr(df):
 p=df.p.to_numpy();theta=df.theta.to_numpy();phi=df.phi.to_numpy();features={'theta':theta,'phi_naive':phi,'cos_theta':np.cos(theta),'sin_phi':np.sin(phi),'cos_phi':np.cos(phi),'nx':np.sin(theta)*np.cos(phi),'ny':np.sin(theta)*np.sin(phi),'nz':np.cos(theta),'theta_squared':theta**2}
 result={'n':len(df),'p_mean':p.mean(),'p_std':p.std(),'pearson':{},'spearman':{},'binned':{}}
 for k,x in features.items():
  result['pearson'][k]=float(np.corrcoef(p,x)[0,1]);result['spearman'][k]=float(spearmanr(p,x).statistic)
 for name,x in [('theta',theta),('phi',phi)]:
  cuts=np.linspace(x.min()-1e-12,x.max()+1e-12,11);binid=np.searchsorted(cuts,x,side='right')-1
  b=pd.DataFrame({'bin':binid,'p':p}).groupby('bin').p.agg(['count','mean','std'])
  result['binned'][name]=b.reset_index().to_dict('records')
  result['binned'][name+'_eta2']=float((b['count']*(b['mean']-p.mean())**2).sum()/((p-p.mean())**2).sum())
 # MI estimated on independent unique observations; no permutation p-value claimed.
 unique=df.drop_duplicates(['p','theta','phi']); tu=unique.theta.to_numpy();pu=unique.phi.to_numpy()
 X=np.column_stack([tu,np.sin(pu),np.cos(pu)])
 result['mi_n_unique_observations']=len(unique)
 result['mi_nats_theta_sinphi_cosphi']=mutual_info_regression(X,unique.p.to_numpy(),n_neighbors=10,random_state=42).tolist()
 return result

def metrics(y,pred):
 y=np.asarray(y);pred=np.asarray(pred);keep=np.isfinite(y)&np.isfinite(pred);n_before=len(y);y=y[keep];pred=pred[keep]
 return {'n':len(y),'n_missing':n_before-len(y),'r2':float(r2_score(y,pred)),'mae':float(mean_absolute_error(y,pred)),'bias':float(np.mean(pred-y))}

def direction_diagnostic(df,trainmask,valmask):
 # A fixed-capacity nonlinear audit, trained only on training source events.
 th=df.theta.to_numpy();ph=df.phi.to_numpy();X=np.c_[th,np.sin(ph),np.cos(ph),np.sin(th)*np.sin(ph),np.sin(th)*np.cos(ph)]
 y=df.p.to_numpy();res={}
 for label,xx in [('theta_only',X[:,:1]),('direction',X)]:
  model=HistGradientBoostingRegressor(max_iter=120,max_depth=3,max_leaf_nodes=8,min_samples_leaf=100,learning_rate=.08,l2_regularization=1,random_state=42)
  model.fit(xx[trainmask],y[trainmask]);res[label]=metrics(y[valmask],model.predict(xx[valmask]))
 res['train_mean']=metrics(y[valmask],np.full(sum(valmask),y[trainmask].mean()))
 return res
out={'paths':{'export':str(EXPORT),'combined':str(COMBINED),'source':str(SOURCE)},'counts':{'raw_rows':len(raw),'export_rows':int(counts.sum()),'combined_events':len(meta),'source_unique_full':len(source),'source_unique_used':len(used),'slots':len(slots),'validation_combined':int(split.sum()),'validation_slots':int(slots.val.sum()),'validation_unique_source':int(used.val_used.sum()),'training_unique_source':int(used.train_used.sum()),'source_overlap_train_val':int((used.val_used&used.train_used).sum()),'missing_export_particle_predictions':int(slots.energy_local_pred.isna().sum())},'split':{'raw_vs_export_same_val_ids':bool(set(esplit[esplit].index)==val_ids),'symmetric_difference_ids':sorted(set(esplit[esplit].index)^val_ids)},'correlation':{},'direction_only_diagnostic':{},'energy_metrics':{},'bin_counts':{}}
for name,df in [('source_all',source),('source_used_unique',used),('source_val_unique',used[used.val_used]),('combined_slots_all',slots),('combined_slots_val',slots[slots.val]),('combined_role_A',slots[slots.role=='A']),('combined_role_B',slots[slots.role=='B'])]:out['correlation'][name]=corr(df)
print('correlation calculated',flush=True)
out['direction_only_diagnostic']['unique_source']=direction_diagnostic(used,used.train_used.to_numpy(),used.val_used.to_numpy())
out['direction_only_diagnostic']['combined_slots']=direction_diagnostic(slots,~slots.val.to_numpy(),slots.val.to_numpy())
for group,sel in [('all',np.ones(len(slots),bool)),('train',~slots.val),('val',slots.val)]:
 out['energy_metrics'][group]={c:metrics(slots.loc[sel,'p'],slots.loc[sel,f'energy_{c}_pred']) for c in ['absolute','trans','local']}
for group,evs in [('all',set(meta.index)),('val',val_ids)]:
 selected=meta.loc[sorted(evs)]
 ab_events=set(counts[counts.index.get_level_values(1).isin(['A','B'])].index.get_level_values(0))
 out['bin_counts'][group]={'raw':{str(k):int(v) for k,v in selected.overlap.value_counts().sort_index().items()},'after_excluding_AplusB':{str(k):int(v) for k,v in selected.loc[selected.index.isin(ab_events),'overlap'].value_counts().sort_index().items()},'events_dropped_as_only_AplusB':sorted(evs-ab_events)}
trainkeys=set(zip(slots.loc[~slots.val,'p'],slots.loc[~slots.val,'theta']));valkeys=set(zip(slots.loc[slots.val,'p'],slots.loc[slots.val,'theta']))
out['split']['p_theta_key_train_val_overlap']=len(trainkeys&valkeys)
out['counts']['unique_p_theta_used']=len(set(zip(slots.p,slots.theta)))
out['counts']['duplicate_p_theta_vs_source_ids']=len(used)-out['counts']['unique_p_theta_used']
# Truth metadata mapping and source-ID soundness.
merged=slots.merge(source[['event_number','p','theta','phi']].rename(columns={'event_number':'source_event'}),on='source_event',suffixes=('_slot','_src'),validate='many_to_one')
out['source_mapping_max_abs_difference']={c:float(np.abs(merged[f'{c}_slot']-merged[f'{c}_src']).max()) for c in ['p','theta','phi']}
# Report wider 4--6, 9--11, 14--16 GeV bin counts on slots and unique sources.
out['momentum_windows']={}
for name,df in [('slots_all',slots),('slots_val',slots[slots.val]),('source_unique_all',source),('source_used_unique',used),('source_val_unique',used[used.val_used])]:
 out['momentum_windows'][name]={str(center):int(((df.p>=center-1)&(df.p<center+1)).sum()) for center in [5,10,15]}
out['absolute_energy_momentum_windows']={}
for group,g in [('all',slots),('val',slots[slots.val])]:
 out['absolute_energy_momentum_windows'][group]={}
 for center in [5,10,15]:
  w=g[(g.p>=center-1)&(g.p<center+1)];pred=w.energy_absolute_pred.to_numpy();truth=w.p.to_numpy();ok=np.isfinite(pred);err=pred[ok]-truth[ok]
  out['absolute_energy_momentum_windows'][group][str(center)]={'n_target_slots':len(w),'n_export_available':int(ok.sum()),'n_missing':int((~ok).sum()),'mae':float(np.abs(err).mean()),'bias':float(err.mean())}
def safe(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x))
OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2,default=safe))
print('DONE',OUT,flush=True)
print(json.dumps({'counts':out['counts'],'split':out['split'],'diagnostic':out['direction_only_diagnostic'],'energy_metrics':out['energy_metrics'],'bin_counts':out['bin_counts'],'momentum_windows':out['momentum_windows']},ensure_ascii=False,indent=2,default=safe))
