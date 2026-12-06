"""Eq.14 in fixed high-dimensional coordinates, with independent gold checks."""
import argparse,json
from pathlib import Path
import torch

def metrics(centroids,gold,encoder_ids):
    if len(centroids)!=len(gold) or len(centroids)!=len(encoder_ids):raise ValueError('Trajectory/gold/encoder length mismatch')
    if len(set(encoder_ids))!=1:raise ValueError('Evaluation coordinate system changed')
    x=torch.as_tensor(centroids,dtype=torch.float64)
    if x.ndim!=2 or len(x)<2 or not torch.isfinite(x).all():raise ValueError('Invalid trajectory')
    initial=float((x[1:]-x[0]).norm(dim=1).mean())
    valid=[i for i,g in enumerate(gold) if g is not None]
    aligned=float(torch.stack([(x[i]-torch.as_tensor(gold[i],dtype=x.dtype)).norm() for i in valid]).mean()) if valid else None
    return {'PD_initial':initial,'gold_aligned_drift':aligned,'gold_coverage':len(valid)/len(x),'dimension':x.shape[1],'encoder_id':encoder_ids[0],'coordinate_space':'fixed_embedding_not_tsne'}

def counterexample():
    old=[1.,0.];new=[0.,1.];gold=[old,old,new,new]
    frozen=[old]*4;adaptive=[old,old,new,new]
    out={}
    for name,states in [('frozen',frozen),('correct_adaptation',adaptive)]:
        row=metrics(states,gold,['fixed_control_encoder_v1']*4)
        row.update(retention=float(states[1]==gold[1]),adaptation=sum(states[i]==gold[i] for i in (2,3))/2,latest_preference_accuracy=float(states[-1]==gold[-1]),kind='synthetic_gold_control')
        out[name]=row
    return out

def run_controls(folder):
    """Measure actual Engine state trajectories against authored, synthetic gold.

    Initial profile is an explicitly supplied prior state, not a tracker inference
    from a single event. Gold affects scoring only and is never passed to Engine.
    """
    import hashlib
    from steer_mem.engine import Engine
    from steer_mem.consistency import ConsistentStore
    from steer_mem.operations import Memory,Plan
    from steer_mem.encoders import mock_encoder,FixedEncoder
    from steer_mem.provenance import source_identity
    torch.set_num_threads(1);out=Path(folder);out.mkdir(parents=True,exist_ok=False)
    def eval_encode(text):
        if 'coffee' in text.lower():return [0.,1.]
        if 'tea' in text.lower():return [1.,0.]
        raise ValueError('No synthetic truth embedding for this text')
    fixed_eval=FixedEncoder(eval_encode,provider='synthetic_control',model='two_drink_truth_space',revision='v1',dimension=2)
    base=mock_encoder(16)
    cases=[
        ('stable','tea','Alice repeatedly prefers tea',False,'prefers',['tea']),
        ('transient','coffee','Alice drank coffee today',False,'drank_today',['tea']),
        ('durable_switch','coffee','Alice now permanently prefers coffee',True,'prefers',['coffee']),
        ('unconfirmed_conflict','tea','Alice tried tea once',False,'prefers',['coffee']),
        ('revocation','__revoked__','Alice revokes her drink preference',True,'prefers',[]),
        ('reversion','tea','Alice now permanently prefers tea again',True,'prefers',['tea'])]
    results={}
    for name,options in [('rule_only',{'rule_only':True}),('learned',{}),('frozen_after_two',{'rule_only':True,'frozen_after':2})]:
        store=ConsistentStore(out/name);engine=Engine(base,store,**options)
        ts='2026-01-01T00:00:00+00:00';text='Alice prefers tea'
        initial=Memory('prior_profile','alice',text,base(text).tolist(),'Alice','prefers','tea',ts,ts,slot='personalized',evidence_ids=('prior1','prior2','prior3','prior4'),support_windows=('2025-12-01','2025-12-08','2025-12-15','2025-12-22'))
        store.execute(Plan('bootstrap_profile','Add','INSERT',initial))
        centroids=[fixed_eval(text).tolist()];golds=[[1.,0.]];trace=[]
        for i,(kind,value,text,explicit,relation,gold) in enumerate(cases):
            ts=f'2026-01-{i+2:02d}T00:00:00+00:00'
            memory=Memory('pd_'+str(i),'alice',text,base(text).tolist(),'Alice',relation,value,ts,ts,conflict_flag=explicit)
            step=engine.ingest(memory)
            profile=[r for r in store.rows('alice') if r.slot=='personalized']
            centroid=torch.stack([fixed_eval(r.text) for r in profile]).mean(0).tolist() if profile else None
            predicted=sorted({r.value for r in profile})
            correct=predicted==sorted(gold)
            trace.append({'case':kind,'predicted_profile_values':predicted,'gold_profile_values':gold,'correct':correct,'action':step.get('selected'),'frozen':step.get('frozen',False),'centroid':centroid})
            centroids.append(centroid);golds.append(None if not gold else fixed_eval(' '.join(gold)).tolist())
        usable=[i for i,c in enumerate(centroids) if c is not None]
        partial=metrics([centroids[i] for i in usable],[golds[i] for i in usable],[fixed_eval.identity]*len(usable))
        stable=[r['correct'] for r in trace if r['case'] in ('stable','transient')]
        changed=[r['correct'] for r in trace if r['case'] in ('durable_switch','revocation','reversion')]
        results[name]={'PD_initial':partial['PD_initial'] if len(usable)==len(centroids) else None,
            'available_stage_PD_initial':partial['PD_initial'],'centroid_coverage':len(usable)/len(centroids),
            'gold_aligned_drift_on_available_centroids':partial['gold_aligned_drift'],
            'gold_and_centroid_coverage':sum(c is not None and g is not None for c,g in zip(centroids,golds))/len(centroids),
            'retention':sum(stable)/len(stable),'adaptation':sum(changed)/len(changed),'latest_preference_accuracy':float(trace[-1]['correct']),
            'trajectory':trace,'steps':engine.records,'store':store.audit('alice')}
    report={'kind':'actual_reconstruction_engine_on_authored_synthetic_controls','initial_profile':'explicit prior evidence state; latent tracker starts cold',
        'base_encoder':base.spec,'evaluation_encoder':fixed_eval.spec,'evaluation_encoder_id':fixed_eval.identity,
        'data_sha256':hashlib.sha256(json.dumps(cases).encode()).hexdigest(),'api_calls':0,'api_cost':0,
        'missing_centroid_policy':'Do not replace empty profile by zero; full Eq14 is undefined if any required centroid is missing',
        **source_identity(),'results':results,'analytical_counterexample':counterexample()}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--analytical-only',action='store_true');a=p.parse_args()
    if a.analytical_only:Path(a.output).write_text(json.dumps(counterexample(),indent=2))
    else:run_controls(a.output)
