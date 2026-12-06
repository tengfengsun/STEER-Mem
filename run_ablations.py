import argparse,json
from pathlib import Path
from steer_mem.smoke import run
from steer_mem.tracker import TrackerConfig

VARIANTS={'full':{},'rule_only':{'rule_only':True},'w_o_Update':{'frozen_after':3},'w_o_Null_space':{'no_projection':True},
    'text_only':{'text_only':True},'graph_only':{'graph_only':True},'w_o_online_tracking':{'config':TrackerConfig(d=16,k=4,tracking=False)},
    'w_o_E':{'config':TrackerConfig(d=16,k=4,alpha=0)},'w_o_C':{'config':TrackerConfig(d=16,k=4,beta=0)},'w_o_D':{'config':TrackerConfig(d=16,k=4,gamma=0)},
    'w_o_residual':{'config':TrackerConfig(d=16,k=4,no_residual=True)},'w_o_projected_input':{'projected_input':False},'w_o_graph_similarity':{'graph_signal':False},
    **{'w_o_L_'+name:{'weights':{name:0.}} for name in ('rec','cons','orth','cls','align','text')}}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mock',action='store_true');p.add_argument('--no-api',action='store_true');p.add_argument('--no-gpu',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
    if not(a.mock and a.no_api and a.no_gpu):raise SystemExit('Offline only')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);summaries={}
    for name,config in VARIANTS.items():
        r=run(out/name,**config);summaries[name]={'selected_actions':[s['selected'] for s in r['steps']], 'parameter_updates':sum(len(s['training']) for s in r['steps']),'store':r['store'],'evidence_kind':'synthetic_execution_not_benchmark'}
    (out/'matrix.json').write_text(json.dumps(summaries,indent=2))
