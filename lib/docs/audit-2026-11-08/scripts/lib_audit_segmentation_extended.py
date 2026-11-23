#!/usr/bin/env python3
"""Read-only CPU audit; no model inference, no fitting, no project writes.
Inputs are the shared one-pass source/export caches, never large CSV files.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/home/user/tamas/models/lib')
KEYS = ['incoming_momentum_A','incoming_theta_A','incoming_momentum_B','incoming_theta_B']
FRAMES = {'absolute': ['x','y','z'], 'trans': ['x_trans','y_trans','z_trans'], 'local': ['x_local','y_local','z_local']}

def read_cache(path):
    path = Path(path)
    if path.suffix in ['.pkl','.pickle']: return pd.read_pickle(path)
    if path.suffix == '.parquet': return pd.read_parquet(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as z: return pd.DataFrame({k:z[k] for k in z.files})
    raise ValueError('Only already extracted pickle/parquet/npz caches are accepted')

def score_const(y, c):
    err = y.astype(np.float64)-float(c)
    mse = float(np.mean(err**2)); var = float(np.var(y.astype(np.float64)))
    return {'constant':float(c), 'mae':float(np.mean(np.abs(err))), 'mse':mse, 'r2':float(1-mse/var) if var else None}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--particle',required=True,choices=['proton','muon','electron','pion']); ap.add_argument('--input-cache',required=True); ap.add_argument('--output-cache'); ap.add_argument('--out',required=True); ap.add_argument('--event-meta'); args=ap.parse_args()
    cache_path=Path(args.input_cache)
    if cache_path.is_dir():
        files=sorted(cache_path.glob('chunk_*.npz')); assert files
        chunks=[read_cache(f) for f in files]
        src=pd.concat(chunks,ignore_index=True); del chunks
        src['particle_origin']=pd.Categorical.from_codes(src['origin'].to_numpy(),['A','B','A+B']); del src['origin']
        out=src
    else:
        src=read_cache(args.input_cache); out=read_cache(args.output_cache) if args.output_cache else None
    meta=pd.read_csv(args.event_meta) if args.event_meta else src
    assert all(c in src for c in ['event_number','energy','particle_origin']); assert all(c in meta for c in ['event_number']+KEYS)
    if out is not None:
        assert len(src)==len(out), (len(src),len(out))
        for col in ['event_number','cellID','particle_origin']:
            if col in out: assert np.array_equal(src[col].to_numpy(),out[col].to_numpy()), col
    module_spec=importlib.util.spec_from_file_location('audit_splits',ROOT/'common/splits.py'); module=importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    split=module.validation_events(meta,.2,42)
    events,owner=np.unique(src['event_number'].to_numpy(np.int64),return_inverse=True)
    val=split.loc[events].to_numpy(bool)
    rng=np.random.default_rng(42); val_ids=rng.permutation(np.flatnonzero(val)); tr_ids=rng.permutation(np.flatnonzero(~val)); tr4000=tr_ids[:4000]
    assert np.array_equal(split.index.to_numpy(),events)
    origin=src['particle_origin'].to_numpy(); e_source=src['energy'].to_numpy(np.float64)
    e_float=e_source.astype(np.float32).astype(np.float64); e_a=np.where(origin=='A',e_float,0.0); shared=np.flatnonzero(origin=='A+B'); correction=None
    need_truth=out is None or any('segmentation_'+frame+'_true' not in out for frame in FRAMES)
    if need_truth and len(shared):
        candidates=[]
        for file in sorted((ROOT/'cache').glob('shared_hits_*.npz')):
            with np.load(file) as z:
                if z['e_a'].shape != shared.shape: continue
                aa,bb=z['e_a'],z['e_b']
                if np.all(np.abs(aa+bb-e_source[shared]) <= 5e-9*np.maximum(1.,np.abs(e_source[shared]))): candidates.append((file,aa.copy(),bb.copy()))
        assert len(candidates)==1, ('existing shared-hit cache not uniquely identifiable',len(shared),len(candidates))
        file,aa,bb=candidates[0]; e_a[shared]=aa.astype(np.float32).astype(np.float64); e_float[shared]=aa.astype(np.float32).astype(np.float64)+bb.astype(np.float32).astype(np.float64); correction=str(file)
    report={'particle':args.particle,'input_cache':str(args.input_cache),'output_cache':args.output_cache,'n_source_rows':len(src),'n_shared_original_rows':len(shared),'existing_shared_cache':correction,'n_events':len(events),'n_val_events':int(val.sum()),'n_train_events_for_baseline':len(tr4000),'baseline_target':'d_true=abs(2*f_A_voxel-1); unweighted occupied voxels','split':'common/splits.py p/theta connected components, val_fraction=.2, seed=42; rng val permutation then train permutation; first4000 train','frames':{}}
    visdir=ROOT/'scripts'/('vizualizations' if args.particle=='proton' else 'vizualizations_'+args.particle)
    if 'overlap' in meta:
        overlap=meta.groupby('event_number',sort=True)['overlap'].first().reindex(events).to_numpy()
    else: overlap=np.full(len(events),-1)
    for frame,coords in FRAMES.items():
        model='segmentation_'+frame; metrics=json.loads((visdir/model/'metrics.json').read_text()); saved=json.loads((visdir/model/'distill/surrogate.json').read_text()); stats=metrics['coordinate_standardization']; g=metrics['config']['grid_size']; limit=metrics['config']['limit']; b=2*limit/g
        flat=np.zeros(len(src),dtype=np.int64); clipped=np.zeros(len(src),dtype=bool)
        for axis,col in zip('xyz',coords):
            z=(src[col].to_numpy(np.float64)-stats[axis+'_mean'])/stats[axis+'_std']
            ind=np.floor((z+limit)/b).astype(np.int64); clipped|=(ind<0)|(ind>=g); flat=flat*g+np.clip(ind,0,g-1)
        key=owner*(g**3)+flat
        unique,first,inv=np.unique(key,return_index=True,return_inverse=True)
        voxel_owner=unique//(g**3); vmask=val[voxel_owner]; trainmask=np.isin(voxel_owner,tr4000); fulltrainmask=~vmask
        e_sum=np.bincount(inv,weights=e_float,minlength=len(unique)); voxel_energy=e_sum.astype(np.float32).astype(np.float64)
        if out is not None and model+'_true' in out:
            truth=out[model+'_true'].to_numpy(dtype=np.float64)[first].astype(np.float32); truth_source='exported voxel truth (CSV precision retained)'
        else:
            a_sum=np.bincount(inv,weights=e_a,minlength=len(unique)); truth=np.clip(a_sum/np.maximum(e_sum,1e-12),0,1).astype(np.float32); truth_source='source energies, existing shared-hit correction, code-matching float32 preprocessing'
        d=np.abs(np.float32(2.)*truth-np.float32(1.)); v=d[vmask]
        train_median=float(np.median(d[trainmask])); train_mean=float(np.mean(d[trainmask],dtype=np.float64)); full_train_median=float(np.median(d[fulltrainmask]))
        rows={'truth_source':truth_source,'n_val_voxels':int(vmask.sum()),'n_val_voxels_saved':saved['n_val'],'n_train4000_voxels':int(trainmask.sum()),'n_train4000_voxels_saved':saved['n_train'],'val_true_decisiveness_mean':float(np.mean(v,dtype=np.float64)),'val_true_decisiveness_median':float(np.median(v)),'val_fraction_pure_d_ge_0_999999':float(np.mean(v>=.999999)),'always_d1':score_const(v,1.),'always_d0':score_const(v,0.),'train4000_median':score_const(v,train_median),'train4000_mean':score_const(v,train_mean),'fulltrain_median':score_const(v,full_train_median),'saved_direct_tree_truth':saved['tree_on_truth_vs_truth'],'saved_distilled_tree_truth':saved['surrogate_vs_truth'],'saved_network_decisiveness_truth':saved['network_vs_truth'],'clipping':{},'voxel_mixing':{}}
        assert rows['n_val_voxels']==saved['n_val'], (args.particle,frame,rows['n_val_voxels'],saved['n_val'])
        assert rows['n_train4000_voxels']==saved['n_train'], (args.particle,frame,rows['n_train4000_voxels'],saved['n_train'])
        if out is not None and model+'_pred' in out:
            p=out[model+'_pred'].to_numpy(dtype=np.float64)[first].astype(np.float32); d_pred=np.abs(np.float32(2.)*p-np.float32(1.)); rows['recomputed_network_decisiveness_mae']=float(np.mean(np.abs(d_pred[vmask]-v),dtype=np.float64)); rows['difference_from_saved_network_mae']=rows['recomputed_network_decisiveness_mae']-saved['network_vs_truth']['mae']
        # Event-normalized f_A=.5 fraction baseline, alongside voxel-unweighted d target.
        den=np.bincount(voxel_owner,weights=voxel_energy,minlength=len(events)); num=np.bincount(voxel_owner,weights=voxel_energy*d.astype(np.float64),minlength=len(events)); per_event=.5*num/np.maximum(den,1e-30); rows['val_fA_half_baseline_event_energy_mae']=float(np.mean(per_event[val]))
        # Mixing is a property of the actual coarse voxel target, not the source cell overlap label.
        mixed=(truth>1e-6)&(truth<1-1e-6); core=(truth>=.2)&(truth<=.8)
        nvoxel=np.bincount(voxel_owner,minlength=len(events))
        mixed_ct=np.bincount(voxel_owner,weights=mixed,minlength=len(events))
        mixed_en=np.bincount(voxel_owner,weights=voxel_energy*mixed,minlength=len(events))
        core_en=np.bincount(voxel_owner,weights=voxel_energy*core,minlength=len(events))
        raw_decisiveness_sum=np.bincount(voxel_owner,weights=d.astype(float),minlength=len(events))
        predicted_event_error=None
        if out is not None and model+'_pred' in out:
            diff=np.abs(p.astype(float)-truth.astype(float))
            predicted_event_error=np.bincount(voxel_owner,weights=voxel_energy*diff,minlength=len(events))/np.maximum(den,1e-30)
        for label,lo,hi in [('all',-np.inf,np.inf),('0%',0,0),('10%',10,10),('20%',20,20),('30%',30,30),('40-100%',40,100)]:
            evsel=val&(overlap>=lo)&(overlap<=hi); sel=evsel[owner]
            if not np.any(sel): continue
            hit_ct=np.bincount(owner,minlength=len(events)); out_ct=np.bincount(owner,weights=clipped,minlength=len(events)); en=np.bincount(owner,weights=e_source,minlength=len(events)); out_en=np.bincount(owner,weights=e_source*clipped,minlength=len(events))
            vsel=evsel[voxel_owner]
            rows['voxel_mixing'][label]={
                'n_events':int(evsel.sum()),'n_voxels':int(vsel.sum()),
                'mixed_definition':'1e-6 < f_A < 1-1e-6; exported labels have six-decimal precision',
                'mixed_voxel_fraction':float(mixed[vsel].mean()),
                'mixed_voxel_energy_fraction':float(np.sum(voxel_energy[vsel]*mixed[vsel])/np.sum(voxel_energy[vsel])),
                'core_voxel_energy_fraction':float(np.sum(voxel_energy[vsel]*core[vsel])/np.sum(voxel_energy[vsel])),
                'event_mean_mixed_voxel_fraction':float(np.mean(mixed_ct[evsel]/np.maximum(nvoxel[evsel],1))),
                'event_mean_mixed_voxel_energy_fraction':float(np.mean(mixed_en[evsel]/np.maximum(den[evsel],1e-30))),
                'event_mean_core_voxel_energy_fraction':float(np.mean(core_en[evsel]/np.maximum(den[evsel],1e-30))),
                'pooled_mean_true_decisiveness':float(d[vsel].mean(dtype=float)),
                'event_mean_true_decisiveness':float(np.mean(raw_decisiveness_sum[evsel]/np.maximum(nvoxel[evsel],1))),
                'event_energy_mean_true_decisiveness':float(np.mean(num[evsel]/np.maximum(den[evsel],1e-30))),
                'network_fraction_event_energy_mae':float(predicted_event_error[evsel].mean()) if predicted_event_error is not None else None,
                'half_fraction_baseline_event_energy_mae':float(per_event[evsel].mean())}
            rows['clipping'][label]={'n_events':int(evsel.sum()),'n_hits':int(sel.sum()),'n_clipped_hits':int(np.sum(clipped&sel)),'hit_fraction':float(np.mean(clipped[sel])),'energy_fraction':float(np.sum(e_source[sel]*clipped[sel])/np.sum(e_source[sel])),'event_mean_hit_fraction':float(np.mean(out_ct[evsel]/np.maximum(hit_ct[evsel],1))),'event_mean_energy_fraction':float(np.mean(out_en[evsel]/np.maximum(en[evsel],1e-30)))}
        report['frames'][frame]=rows
        print(args.particle,frame,'nval',len(v),'d1_MAE',rows['always_d1']['mae'],'direct_tree_MAE',saved['tree_on_truth_vs_truth']['mae'],'clipE',rows['clipping']['all']['energy_fraction'],flush=True)
    Path(args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__': main()
