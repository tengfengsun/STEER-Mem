"""Official file readers; conversion to timestamped memory is explicitly separate."""
import csv,json,hashlib,re
from pathlib import Path

def verify(path,sha256):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha256:raise ValueError('Dataset hash mismatch')

def personamem(questions,contexts):
    shared={}
    with Path(contexts).open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if len(row)!=1:raise ValueError('Unexpected official context schema')
            key,value=next(iter(row.items()))
            if key in shared:raise ValueError('Duplicate context')
            shared[key]=value
    seen=set()
    with Path(questions).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            id=row['question_id'];end=int(row['end_index_in_shared_context']);history=shared[row['shared_context_id']]
            if id in seen or not -1<=end<=len(history):raise ValueError('Invalid question/prefix')
            seen.add(id)
            yield {'question_id':id,'persona_id':row['persona_id'],'question_type':row['question_type'],
                'question':row['user_question_or_message']+'\n'+row['all_options'],'target':row['correct_answer'],
                'messages':history[:end],'source_cutoff':end,'requires_reviewed_role_timestamp_conversion':True}

def locomo(path):
    for sample in json.loads(Path(path).read_text(encoding='utf-8')):
        conversation=sample['conversation'];sessions=[]
        for name in sorted((k for k in conversation if re.fullmatch(r'session_\d+',k)),key=lambda k:int(k.split('_')[1])):
            sessions.append({'session_id':name,'date_time':conversation[name+'_date_time'],'turns':conversation[name]})
        yield {'conversation_id':sample['sample_id'],'sessions':sessions,'qa':[{'question_id':str(i),'question_type':q['category'],'question':q['question'],'target':q['answer']} for i,q in enumerate(sample['qa']) if q['category'] in (1,2,3,4)],
            'requires_reviewed_speaker_caption_timestamp_conversion':True}
