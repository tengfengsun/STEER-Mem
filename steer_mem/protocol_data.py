"""Lossless official-data views. Ingestion and evaluation answers are separated."""
from dataclasses import dataclass,asdict
from pathlib import Path
from copy import deepcopy
from collections import Counter
import csv,json,hashlib,re

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

@dataclass(frozen=True)
class IngestionView:
    dataset:str
    revision:str
    stream_id:str
    persona_scope:str
    cutoff:int|None
    messages:tuple
    source_hashes:tuple
    def cache_key(self,*,models,method,seed,code_hash):
        def reject_gold(obj):
            if isinstance(obj,dict):
                for key,value in obj.items():
                    if str(key).lower() in ('target','reference','correct_answer','groundtruth_info','gold','answer'):raise ValueError('Evaluation answers cannot enter a memory cache key/config')
                    reject_gold(value)
            elif isinstance(obj,(list,tuple)):
                for value in obj:reject_gold(value)
        reject_gold(models);reject_gold(method)
        return digest({'input':asdict(self),'models':models,'method':method,'seed':seed,'code_hash':code_hash})

@dataclass(frozen=True)
class EvaluationQuestion:
    question_id:str
    conversation_id:str
    category:str
    question:str
    reference:object
    options:object=None
    evidence:tuple=()

def personamem_views(folder,revision):
    folder=Path(folder);qpath=folder/'questions_128k.csv';cpath=folder/'shared_contexts_128k.jsonl'
    contexts={}
    for line in cpath.read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if len(row)!=1:raise ValueError('Official context record must have one ID')
        key,messages=next(iter(row.items()))
        if key in contexts:raise ValueError('Duplicate shared context')
        contexts[key]=messages
    source_hashes=(hashlib.sha256(qpath.read_bytes()).hexdigest(),hashlib.sha256(cpath.read_bytes()).hexdigest())
    seen=set()
    with qpath.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            qid=row['question_id'];context_id=row['shared_context_id'];end=int(row['end_index_in_shared_context'])
            if qid in seen or not -1<=end<=len(contexts[context_id]):raise ValueError('Invalid question identity/cutoff')
            seen.add(qid);prefix=contexts[context_id][:end]
            frames=tuple({'source_turn_id':context_id+':'+str(i),'source_role':message['role'],
                'content':message['content'],'source_message':deepcopy(message),'order':[i],
                'session_id':None,'valid_time':None,'observed_time':None,'time_status':'not_supplied_as_structured_timestamp'} for i,message in enumerate(prefix))
            view=IngestionView('PersonaMem-v1-128k',revision,context_id,row['persona_id'],end,frames,source_hashes)
            question=EvaluationQuestion(qid,context_id,row['question_type'],row['user_question_or_message'],row['correct_answer'],row['all_options'])
            yield view,question

def locomo_views(path,revision,categories=(1,2,3,4)):
    path=Path(path);source_hash=hashlib.sha256(path.read_bytes()).hexdigest();seen=set()
    for sample in json.loads(path.read_text(encoding='utf-8')):
        sid=str(sample['sample_id'])
        if sid in seen:raise ValueError('Duplicate conversation')
        seen.add(sid);conv=sample['conversation'];speakers=(conv['speaker_a'],conv['speaker_b'])
        if len(set(speakers))!=2:raise ValueError('Distinct human speakers required')
        frames=[];dialogue_ids=set()
        sessions=sorted((k for k in conv if re.fullmatch(r'session_\d+',k)),key=lambda x:int(x.split('_')[1]))
        for session in sessions:
            number=int(session.split('_')[1]);raw_time=conv[session+'_date_time']
            for i,turn in enumerate(conv[session]):
                if turn['speaker'] not in speakers or turn['dia_id'] in dialogue_ids:raise ValueError('Unknown speaker/duplicate dialogue ID')
                dialogue_ids.add(turn['dia_id']);caption=turn.get('blip_caption')
                frames.append({'source_turn_id':sid+':'+turn['dia_id'],'dia_id':turn['dia_id'],'speaker':turn['speaker'],
                    'persona_scope':sid+':speaker:'+str(speakers.index(turn['speaker'])),
                    'participating_speakers':list(speakers),'source_role':'human_speaker',
                    'content':turn['text'],'caption':caption,'img_url':deepcopy(turn.get('img_url')),
                    'official_caption_rendering':turn['text']+(' and shared '+caption if caption else ''),
                    'source_turn':deepcopy(turn),'session_id':session,'source_session_time':raw_time,
                    'order':[number,i],'valid_time':None,'observed_time':None,'time_status':'session_wall_time_preserved_timezone_not_supplied'})
        view=IngestionView('LOCOMO',revision,sid,'two_separate_speaker_scopes',None,tuple(frames),(source_hash,))
        questions=tuple(EvaluationQuestion(sid+':'+str(i),sid,str(q['category']),q['question'],deepcopy(q['answer']),evidence=tuple(q.get('evidence',())))
            for i,q in enumerate(sample['qa']) if q['category'] in categories)
        yield view,questions

def batches(messages,size=16):
    if type(size) is not int or size<1:raise ValueError('Positive batch size required')
    block=[];session=None
    for message in messages:
        current=message.get('session_id')
        if block and (current!=session or len(block)==size):yield tuple(block);block=[]
        block.append(message);session=current
    if block:yield tuple(block)

def audit_official(root):
    root=Path(root);manifest=json.loads((root/'data/official/manifest.json').read_text())
    for row in manifest:
        if hashlib.sha256((root/row['path']).read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Official file checksum mismatch')
    revisions={row['dataset']:row['revision'] for row in manifest}
    categories=Counter();roles=Counter();keys=set();negative=0;n=0;final_chunks=0
    for view,q in personamem_views(root/'data/official/personamem',revisions['personamem']):
        n+=1;categories[q.category]+=1;roles.update(m['source_role'] for m in view.messages)
        keys.add((view.persona_scope,view.stream_id,view.cutoff));negative+=view.cutoff==-1
        blocks=list(batches(view.messages));assert sum(map(len,blocks))==len(view.messages)
        final_chunks+=bool(blocks and len(blocks[-1])<16)
    conversations=questions=turns=captions=images=0;batch_count=0;session_count=0
    for view,qa in locomo_views(root/'data/official/locomo/data/locomo10.json',revisions['locomo']):
        conversations+=1;questions+=len(qa);turns+=len(view.messages)
        captions+=sum(bool(m['caption']) for m in view.messages);images+=sum(bool(m['img_url']) for m in view.messages)
        blocks=list(batches(view.messages));assert sum(map(len,blocks))==len(view.messages)
        assert all(len({m['session_id'] for m in block})==1 for block in blocks)
        batch_count+=len(blocks);session_count+=len({m['session_id'] for m in view.messages})
    return {'source_files':manifest,'personamem':{'questions':n,'categories':dict(categories),'unique_prefix_scopes':len(keys),'negative_one_cutoffs':negative,
        'roles_counted_over_question_prefixes':dict(roles),'prefixes_with_partial_final_batch':final_chunks,'legal_prefix_slicing':'official Python exclusive [:end], including -1'},
        'locomo':{'conversations':conversations,'selected_questions':questions,'turns':turns,'sessions':session_count,'caption_turns':captions,'image_url_turns':images,'session_preserving_batches':batch_count},
        'all_turns_preserved_and_final_flush_verified':True,'random_splits_created':False,
        'unresolved':['RGMem role/system conversion','RGMem speaker ownership convention','timestamp timezone/turn-clock conversion','RGMem caption and token-budget protocol'],
        'formal_protocol_frozen':False}
