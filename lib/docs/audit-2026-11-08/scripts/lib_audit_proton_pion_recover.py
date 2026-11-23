#!/usr/bin/env python3
"""Read-only recovery audit. All artifacts are written under /tmp.
Use standalone particle aggregates for exact complete E_sum, cross-checked
against combined-event energy conservation and hit multiplicity. No missing
shared-cell energy is assigned arbitrarily. Original models are never loaded.
"""
import sys
sys.dont_write_bytecode=True
import json, importlib.util, time
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(4)
ROOT=Path('/home/user/tamas/models/lib');TMP=Path('/tmp')
import types
old=types.SimpleNamespace()
spec=importlib.util.spec_from_file_location('audit_splits',ROOT/'common/splits.py')
old.splitmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(old.splitmod)
old.PARTS={'proton':('vizualizations','csv/hits_with_model_outputs.csv'), 'pion':('vizualizations_pion','csv_pion/pion_hits_with_model_outputs.csv')}
SYSTEMS=old.SYSTEMS=['absolute','trans','local']
KEYS=old.KEYS=['incoming_momentum_A','incoming_theta_A','incoming_momentum_B','incoming_theta_B']
PREDS=old.PREDS=['energy_'+s+'_pred' for s in SYSTEMS]
old.COORDS=[c+s for s in ['', '_trans','_local'] for c in 'xyz']
old.SEG=['segmentation_'+s+'_'+v for s in SYSTEMS for v in ['true','pred']]
def scores(y,p,w=None):
 if w is None:w=np.ones(len(y))
 mse=np.average((p-y)**2,weights=w);var=np.average((y-np.average(y,weights=w))**2,weights=w)
 return dict(n=len(y),mae=float(np.average(np.abs(p-y),weights=w)),rmse=float(np.sqrt(mse)),bias=float(np.average(p-y,weights=w)),r2=float(1-mse/var))
old.scores=scores

def scan(part):
 cache=TMP/f'lib_audit_{part}_particles.csv';infofile=TMP/f'lib_audit_{part}_scan.json'
 if cache.exists() and infofile.exists():return pd.read_csv(cache),json.loads(infofile.read_text())
 folder,rel=old.PARTS[part];path=ROOT/'scripts'/rel;t0=time.time()
 cols=['event_number','overlap','cellID','particle_origin','energy']+KEYS+PREDS
 cols+=old.COORDS+old.SEG
 print(part,'reading minimal output columns',flush=True)
 raw_cache=TMP/f'lib_audit_{part}_recovery_raw.parquet'
 if raw_cache.exists():
  raw=pd.read_parquet(raw_cache)
  if not set(cols).issubset(raw.columns):raw=pd.read_csv(path,usecols=cols,engine='pyarrow');raw.to_parquet(raw_cache,index=False)
 else:
  raw=pd.read_csv(path,usecols=cols,engine='pyarrow');raw.to_parquet(raw_cache,index=False)
 ev=raw.event_number.to_numpy(np.int64);origin=raw.particle_origin.to_numpy();side=(origin!='A').astype(np.int8)
 raw['side']=side
 meta=raw[['event_number','overlap']+KEYS].drop_duplicates('event_number').sort_values('event_number').reset_index(drop=True)
 split=old.splitmod.validation_events(meta,.2,42);meta['is_val']=split.loc[meta.event_number].to_numpy();meta.to_csv(TMP/f'lib_audit_{part}_events.csv',index=False)
 print(part,'event metadata saved, rows',len(raw),'seconds',time.time()-t0,flush=True)
 if True:
  segdir=TMP/f'lib_audit_{part}_segchunks';segdir.mkdir(exist_ok=True)
  for ci,start in enumerate(range(0,len(raw),400000)):
   stop=min(start+400000,len(raw));sl=slice(start,stop)
   seg={'event_number':ev[sl].astype(np.int32),'origin':np.where(origin[sl]=='A+B',2,side[sl]).astype(np.uint8),'energy':raw.energy.to_numpy(np.float64)[sl]}
   for c in old.COORDS:seg[c]=raw[c].to_numpy(np.float64)[sl]
   for c in old.SEG:seg[c]=raw[c].to_numpy(np.float32)[sl]
   np.savez(segdir/f'chunk_{ci:04d}.npz',**seg)
  print(part,'segchunks ready',flush=True)
 # Keep network outputs from the exported row, including B on A+B rows.
 preds=raw[['event_number','side']+PREDS].drop_duplicates(['event_number','side'])
 slots=pd.concat([meta.assign(side=s) for s in [0,1]],ignore_index=True).sort_values(['event_number','side']).reset_index(drop=True)
 slots=slots.merge(preds,on=['event_number','side'],how='left',validate='one_to_one')
 slots['truth_p']=np.where(slots.side,slots.incoming_momentum_B,slots.incoming_momentum_A)
 slots['truth_theta']=np.where(slots.side,slots.incoming_theta_B,slots.incoming_theta_A)
 agpath=TMP/f'lib_audit_{part}_source_exact.parquet'
 ag=pd.read_parquet(agpath)
 from scipy.spatial import cKDTree
 distance,index=cKDTree(ag[['incoming_momentum','incoming_theta']].to_numpy()).query(slots[['truth_p','truth_theta']].to_numpy(),k=2)
 delta=slots[['truth_p','truth_theta']].to_numpy()-ag[['incoming_momentum','incoming_theta']].to_numpy()[index[:,0]]
 assert np.max(np.abs(delta[:,0]))<5.1e-9 and np.max(np.abs(delta[:,1]))<5.1e-10, ('source rounding bounds',np.abs(delta).max(axis=0))
 assert np.min(distance[:,1])>1e-6, ('ambiguous source match',distance[:,1].min())
 for column in ['event_id','total_hit_energy','total_hit_energy_f32','num_hits']:
  slots[column]=ag[column].to_numpy()[index[:,0]]
 print(part,'aggregate matches',slots.total_hit_energy.notna().sum(),'/',len(slots),flush=True)
 assert slots.total_hit_energy.notna().all(), slots[slots.total_hit_energy.isna()].head().to_dict()
 slots=slots.rename(columns={'total_hit_energy':'E_sum','num_hits':'n_hits','event_id':'source_event'})
 pure=raw[raw.particle_origin!='A+B'].groupby(['event_number','side']).agg(pure_E=('energy','sum'),pure_n=('energy','size')).reset_index()
 shared=raw[raw.particle_origin=='A+B'].groupby('event_number').agg(shared_E=('energy','sum'),shared_n=('energy','size')).reset_index()
 slots=slots.merge(pure,on=['event_number','side'],how='left').merge(shared,on='event_number',how='left')
 for c in ['pure_E','pure_n','shared_E','shared_n']:slots[c]=slots[c].fillna(0)
 expected_n=slots.pure_n+slots.shared_n
 assert (slots.n_hits==expected_n).all(),('n_hits mismatch',slots.loc[slots.n_hits!=expected_n,['event_number','side','n_hits','pure_n','shared_n']].head().to_dict())
 paired_E=slots.groupby('event_number').E_sum.sum();observed_E=raw.groupby('event_number').energy.sum();diff=paired_E-observed_E
 pure_diff=slots.loc[slots.shared_n==0,'E_sum']-slots.loc[slots.shared_n==0,'pure_E']
 assert diff.abs().max()<1e-6,('combined E conservation',diff.abs().max())
 assert pure_diff.abs().max()<1e-6,('pure E conservation',pure_diff.abs().max())
 deficit=slots.E_sum-slots.pure_E
 assert (deficit>=-1e-6).all()
 assert (deficit<=slots.shared_E+1e-6).all()
 # Explicit source-shower identifiers allow checking true group disjointness.
 train_src=set(slots.loc[~slots.is_val,'source_event']);val_src=set(slots.loc[slots.is_val,'source_event'])
 assert not train_src&val_src
 info={'source':str(path),'rows':len(raw),'particle_slots':len(slots),'combined_events':len(meta),'validation_events':int(meta.is_val.sum()),'validation_slots':int(slots.is_val.sum()),'n_missing_export_predictions':int(slots.energy_absolute_pred.isna().sum()),'n_missing_val_export_predictions':int(slots.loc[slots.is_val,'energy_absolute_pred'].isna().sum()),'shared_rows':int((origin=='A+B').sum()),'E_sum_method':'Complete standalone hit aggregation; unique nearest p/theta match bounded by CSV rounding (5.1e-9 GeV/c, 5.1e-10 rad), second nearest >1e-6; all matches validated by hit counts and combined-event energy conservation; fits use per-hit float32 E_sum','aggregate_source':str(agpath),'source_match_max_p_theta_abs_difference':np.abs(delta).max(axis=0).tolist(),'source_match_second_nearest_min_distance':float(distance[:,1].min()),'max_abs_combined_E_discrepancy_GeV':float(diff.abs().max()),'max_abs_unshared_slot_E_discrepancy_GeV':float(pure_diff.abs().max()),'max_abs_n_hits_discrepancy':int(np.max(np.abs(slots.n_hits-expected_n))),'source_train_val_overlap':len(train_src&val_src),'n_source_showers':len(train_src|val_src),'segchunks':str(TMP/f'lib_audit_{part}_segchunks'),'seconds':time.time()-t0}
 slots['E_sum_f64']=slots.E_sum;slots['E_sum']=slots.total_hit_energy_f32
 slots.to_csv(cache,index=False);infofile.write_text(json.dumps(info,indent=2))
 print(part,'cached complete',info,flush=True)
 return slots,info

def fit(df,target,lo,hi,intercept,unique=False,uniform=False):
 d=df[df.truth_p.between(lo,hi,inclusive='left')].copy()
 if unique:d=d.drop_duplicates('source_event')
 d=d[np.isfinite(d[target])]
 tr=d[~d.is_val];va=d[d.is_val]
 def wt(x):
  if not uniform:return np.ones(len(x))
  bins=np.floor(x.truth_p.to_numpy()).astype(int);counts=np.bincount(bins,minlength=21);return 1/counts[bins]
 w=wt(tr);v=wt(va);X=np.column_stack([tr.E_sum,np.ones(len(tr))]) if intercept else tr.E_sum.to_numpy()[:,None]
 coef=np.linalg.lstsq(X*np.sqrt(w)[:,None],tr[target]*np.sqrt(w),rcond=None)[0];a=float(coef[0]);b=float(coef[1]) if intercept else 0.
 return {'a':a,'b':b,'n_train':len(tr),'n_val':len(va),'unit':'unique_source' if unique else 'event_particle_slot','uniform_1GeV_bins':uniform,'p_range':[lo,hi],'validation':old.scores(va[target].to_numpy(),a*va.E_sum.to_numpy()+b,v)}

def main():
 report={'method':'Grouped train-only least squares, held-out grouped validation, same formula p=a*E_sum+b and p=a*E_sum for proton/pion; momentum p (GeV/c) and detected energy E_sum (GeV). Comparisons also reweighted to uniform 1 GeV p bins and deduplicated by original source_event. No neural model modification or training.','particles':{}}
 for part in ['proton','pion']:
  d,info=scan(part);r={'scan':info,'fits':{},'truth_p_spectrum':{'min':float(d.truth_p.min()),'max':float(d.truth_p.max()),'mean':float(d.truth_p.mean()),'hist_1GeV_slots':np.histogram(d.truth_p,np.arange(21))[0].tolist(),'hist_1GeV_unique':np.histogram(d.drop_duplicates('source_event').truth_p,np.arange(21))[0].tolist()}}
  for lo,hi in [(0,20),(1,20),(5,15)]:
   for unique in [False,True]:
    for uniform in [False,True]:
     for target in ['truth_p']+PREDS:
      for intercept in [False,True]:
       key=f'{target}|p{lo}-{hi}|unique={unique}|uniform={uniform}|intercept={intercept}'
       r['fits'][key]=fit(d,target,lo,hi,intercept,unique,uniform)
  r['network_validation']={}
  for system in SYSTEMS:
   target='energy_'+system+'_pred';sel=d.is_val&d[target].notna();sc=old.scores(d.loc[sel,'truth_p'].to_numpy(),d.loc[sel,target].to_numpy())
   sc['saved']=json.loads((ROOT/'scripts'/old.PARTS[part][0]/('energy_'+system)/'metrics.json').read_text())['validation'];r['network_validation'][system]=sc
  # Direct mean detector response is more interpretable than reciprocal inverse-regression slope.
  r['detected_energy_by_true_p_bin']={}
  ud=d.drop_duplicates('source_event');ud=ud[ud.is_val]
  for lo,hi in [(1,5),(5,10),(10,15),(15,20)]:
   q=ud[ud.truth_p.between(lo,hi,inclusive='left')];r['detected_energy_by_true_p_bin'][f'{lo}-{hi}']={'n':len(q),'mean_p':float(q.truth_p.mean()),'mean_E_sum':float(q.E_sum.mean()),'mean_E_over_p':float((q.E_sum/q.truth_p).mean()),'median_E_over_p':float((q.E_sum/q.truth_p).median())}
  report['particles'][part]=r;Path('/tmp/lib_audit_proton_pion.json').write_text(json.dumps(report,indent=2))
 print('ALL DONE',flush=True)
 for part,r in report['particles'].items():
  print(part)
  for target in ['truth_p','energy_absolute_pred']:
   for intercept in [False,True]:
    k=f'{target}|p1-20|unique=True|uniform=True|intercept={intercept}';print(k,r['fits'][k])
  print(r['detected_energy_by_true_p_bin'])
if __name__=='__main__':main()
