import hashlib,json,math
from collections import defaultdict
from pathlib import Path
from .engine import Engine

def aggregate(rows):
    if not rows:raise ValueError('No predictions')
    ids=[(r['conversation_id'],r['question_id']) for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate evaluation identity')
    conditions={r['condition_id'] for r in rows}
    if len(conditions)!=1:raise ValueError('Mixed model/dataset/evaluation conditions')
    groups=defaultdict(list)
    for r in rows:
        value=r['judge_score']
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid score')
        groups[str(r['question_type'])].append(value)
    categories={k:{'count':len(v),'accuracy':100*sum(v)/len(v)} for k,v in groups.items()}
    micro=100*sum(r['judge_score'] for r in rows)/len(rows)
    scores=[v['accuracy'] for v in categories.values()]
    if not min(scores)-1e-10<=micro<=max(scores)+1e-10:raise AssertionError('Convex hull violation')
    return {'categories':categories,'micro':micro,'macro':sum(scores)/len(scores),'N':len(rows),'condition_id':next(iter(conditions))}

def evaluate(engine,stream,questions,generate,judge,metadata):
    if not isinstance(engine,Engine):raise TypeError('STEER evaluator requires actual reconstruction Engine')
    for memory in stream:engine.ingest(memory)
    condition=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest();rows=[]
    for q in questions:
        context=engine.query(q['question'],q['user_id'])
        # Reference is available to judge only, never generation or memory updates.
        prediction=generate(q['question'],context)
        result=judge(q['question'],prediction,q['target'])
        rows.append({'question_id':q['question_id'],'conversation_id':q['conversation_id'],'question_type':q['question_type'],
            'prediction':prediction,'target':q['target'],'judge_score':float(result),'judge_model':metadata['judge_model'],
            'condition_id':condition,'metadata':metadata})
    return rows,aggregate(rows)

def persona_score(question,prediction,target):
    """Parity with pinned official PersonaMem Evaluation.extract_answer.

    Source revision and SHA256 are recorded in phase6_source_manifest.json.
    The whole-response fallback is official behavior, not tuned on QA gold.
    """
    import re
    def options(text):
        pairs=re.findall(r'\(([a-d])\)',text.lower())
        return set(pairs or re.findall(r'\b([a-d])\b',text.lower()))
    tail=prediction.strip()
    if '<final_answer>' in tail:tail=tail.split('<final_answer>')[-1].strip()
    if tail.endswith('</final_answer>'):tail=tail[:-len('</final_answer>')].strip()
    correct=target.lower().strip('() ')
    return float(options(tail)=={correct} or options(prediction)=={correct})

def main(dataset):
    import argparse,importlib
    p=argparse.ArgumentParser();p.add_argument('--factory',required=True,help='Reviewed local module:function returning engine,stream,questions,generate,judge,metadata')
    p.add_argument('--output',required=True);p.add_argument('--mock',action='store_true');p.add_argument('--no-api',action='store_true');p.add_argument('--no-gpu',action='store_true');p.add_argument('--execute-real',action='store_true')
    a=p.parse_args()
    if not (a.mock and a.no_api and a.no_gpu):
        from .ledger import real_guard
        real_guard(a.execute_real)
        raise RuntimeError('Real benchmark preflight blocked: official conversion and service acceptance not established')
    module,fn=a.factory.split(':');args=getattr(importlib.import_module(module),fn)()
    metadata=args[-1]
    if metadata.get('service_kind')!='synthetic_offline':raise ValueError('Mock mode cannot accept real-service metadata')
    rows,summary=evaluate(*args)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
