"""Run the released L0 topic/summary functions with explicitly injected providers.

No missing persona-generation service is invented. Raw benchmark conversion is
separate; system/speaker/caption cases must be reviewed before entering here.
"""
import ast,hashlib,importlib.util,logging
from datetime import datetime
from pathlib import Path
from .operations import Memory

def native_functions():
    root=Path(__file__).resolve().parents[1]
    path=root/'config/new_prompts.py'
    spec=importlib.util.spec_from_file_location('_reconstruction_original_prompts',path)
    prompts=importlib.util.module_from_spec(spec);spec.loader.exec_module(prompts)
    logger=logging.getLogger('reconstruction.native_l0');logger.disabled=True
    env={'prompts':prompts,'logger':logger}
    loader=root/'l0_memory/data_processing/loader.py'
    fn=next(x for x in ast.parse(loader.read_text(encoding='utf-8')).body if isinstance(x,ast.FunctionDef) and x.name=='format_dialogue_chunk')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(loader),'exec'),env)
    source=root/'l0_memory/memory_generation/processor.py'
    functions=[x for x in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(x,ast.FunctionDef)]
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),env)
    return env,hashlib.sha256(path.read_bytes()).hexdigest()

class L0Bridge:
    def __init__(self,llm,encoder,claim_extractor,*,model,role_id=1):
        self.llm=llm;self.encoder=encoder;self.claim_extractor=claim_extractor;self.model=model;self.role_id=role_id
        self.functions,self.prompt_sha256=native_functions();self.trace=[]
    def extract(self,turns,user_id):
        if not turns:raise ValueError('No dialogue')
        if any(t.get('role') not in ('user','assistant') for t in turns):raise ValueError('System/speaker conversion protocol not resolved')
        if any(t.get('blip_caption') for t in turns):raise ValueError('Caption conversion requires explicit protocol')
        if len({t['session_id'] for t in turns})!=1:raise ValueError('Split batches at session boundary before L0')
        timestamps=[t['created_at'] for t in turns]
        dates=[datetime.fromisoformat(t) for t in timestamps]
        if any(t.tzinfo is None for t in dates) or dates!=sorted(dates) or len(set(timestamps))!=len(timestamps):raise ValueError('Unique chronological timezone-aware timestamps required')
        if any(t['user_id']!=user_id or t['role_id']!=self.role_id for t in turns):raise ValueError('Dialogue scope mismatch')
        topics=self.functions['split_topics_from_chunk'](turns,self.llm,model_override=self.model)
        if not isinstance(topics,list):raise ValueError('Topic output must be list')
        out=[];used=set()
        for topic in topics:
            start=topic['start_created_at'];end=topic['end_created_at']
            if start not in timestamps or end not in timestamps:raise ValueError('Topic boundaries outside observed input')
            a,b=timestamps.index(start),timestamps.index(end)
            indices=set(range(a,b+1))
            if b<a or used&indices:raise ValueError('Reversed/overlapping topic')
            segment=turns[a:b+1]
            doc=self.functions['generate_l0_summary'](segment,user_id,self.role_id,start,self.llm,model_override=self.model)
            if not doc or not doc.get('core_fact'):raise ValueError('L0 summary failed; no silent skip')
            claim=self.claim_extractor(doc,segment)
            if set(claim)!= {'entity','relation','value','conflict_flag'}:raise ValueError('Explicit structured claim/evidence contract required')
            if type(claim['conflict_flag']) is not bool:raise ValueError('Conflict flag must be explicit Boolean')
            e=self.encoder(doc['core_fact'])
            out.append(Memory(doc['memory_id'],user_id,doc['core_fact'],e.tolist(),claim['entity'],claim['relation'],claim['value'],end,end,
                evidence_ids=tuple(t.get('message_id',t['created_at']) for t in segment),conflict_flag=claim['conflict_flag'],source_document=doc))
            used|=indices
        self.trace.append({'stage':'original_l0_topic_and_summary','model':self.model,'prompt_sha256':self.prompt_sha256,
            'input_turns':len(turns),'output_memories':len(out),'unassigned_turns':[i for i in range(len(turns)) if i not in used],
            'scope':user_id,'claim_extraction':'explicit_reconstruction_callback; no QA arguments'})
        return out
    def ingest(self,engine,turns,user_id):
        memories=self.extract(turns,user_id)
        return [engine.ingest(m) for m in memories]
