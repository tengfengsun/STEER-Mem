import argparse,hashlib,json,tempfile
from pathlib import Path
import torch
from .encoders import mock_encoder
from .operations import Memory
from .consistency import ConsistentStore
from .engine import Engine
from .evaluation import evaluate
from .provenance import source_identity
from dataclasses import asdict

def stream(encoder):
    values=[('tea','Alice prefers tea',False),('tea','Alice repeatedly chooses tea',False),('tea','Tea is Alice preferred drink',False),
        ('coffee','Alice now prefers coffee permanently',True),('__revoked__','Alice revokes the drink preference',True),('tea','Alice returns to preferring tea',True)]
    rows=[]
    for i,(value,text,conflict) in enumerate(values):
        rows.append(Memory('control'+str(i),'alice',text,encoder(text).tolist(),'Alice','prefers',value,f'2026-01-{i+1:02d}T00:00:00+00:00',f'2026-01-{i+1:02d}T00:00:00+00:00',conflict_flag=conflict))
    return rows

def run(folder,**variant):
    torch.set_num_threads(1);out=Path(folder);out.mkdir(parents=True,exist_ok=False)
    enc=mock_encoder(16);store=ConsistentStore(out/'state',text_only=variant.get('text_only',False),graph_only=variant.get('graph_only',False))
    engine=Engine(enc,store,**variant);memories=stream(enc)
    # Extractive mock QA consumes actual retrieved context. No reference access.
    def generate(question,context):return context
    def judge(question,prediction,target):return float(target.lower() in prediction.lower())
    metadata={'service_kind':'synthetic_offline','base_encoder':enc.spec,'judge_model':'synthetic_substring_contract','generation_model':'retrieved_context_echo',
        'dataset':'six_authored_control_events_not_benchmark','data_sha256':hashlib.sha256(json.dumps([m.dict() for m in memories],sort_keys=True).encode()).hexdigest(),'api_calls':0,'api_cost':0,'seed':variant.get('seed',17),
        'tracker_config':asdict(engine.config),'variant':{k:asdict(v) if hasattr(v,'__dataclass_fields__') else v for k,v in variant.items()},
        'prompt_sha256':hashlib.sha256(b'synthetic context echo; no LLM prompt').hexdigest(),**source_identity()}
    questions=[{'question_id':'q1','conversation_id':'control','question_type':'contract','question':'tea','target':'tea','user_id':'alice'}]
    rows,summary=evaluate(engine,memories,questions,generate,judge,metadata)
    report={'metadata':metadata,'summary':summary,'predictions':rows,'trace':engine.trace,'steps':engine.records,'parameter_inventory':engine.policy.inventory(),'store':store.audit('alice')}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mock',action='store_true');p.add_argument('--no-api',action='store_true');p.add_argument('--no-gpu',action='store_true');p.add_argument('--output',required=True);p.add_argument('--rule-only',action='store_true');a=p.parse_args()
    if not(a.mock and a.no_api and a.no_gpu):raise SystemExit('This entry is offline only: --mock --no-api --no-gpu required')
    report=run(a.output,rule_only=a.rule_only);print(json.dumps({'source':report['metadata']['dataset'],'trace':report['trace'],'store':report['store']}))
