"""Frozen reconstruction conversion and actual semantic embedding; no QA targets."""
import json,hashlib,sqlite3,time,threading
from pathlib import Path
from datetime import datetime,timedelta,timezone
from dataclasses import replace
import torch,numpy as np
from .encoders import FixedEncoder
from .operations import Memory
from .l0_bridge import native_functions
from .paid_api import LLM,parse_json,canonical

class SemanticEncoder(FixedEncoder):
    def __init__(self,model_path,folder):
        from transformers import AutoModel,AutoTokenizer
        self.path=Path(model_path);self.folder=Path(folder);self.db=self.folder/'semantic_embedding.sqlite'
        self.tokenizer=AutoTokenizer.from_pretrained(model_path,padding_side='left',local_files_only=True)
        self.network=AutoModel.from_pretrained(model_path,torch_dtype=torch.float16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
        self.stats={'calls':0,'cache_hits':0,'seconds':0.,'chunked_inputs':0}
        self._gpu_lock=threading.RLock()
        with sqlite3.connect(self.db) as db:db.execute('CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY,vector BLOB)')
        identity={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.path.glob('*.json')}
        self.weights={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.path.glob('*.safetensors')}
        revision=hashlib.sha256(canonical({**identity,**self.weights}).encode()).hexdigest()
        super().__init__(self.encode,provider='local_official_Qwen',model='Qwen/Qwen3-Embedding-8B',revision=revision,dimension=3072,normalize=True)
    def encode(self,text):
        with self._gpu_lock:return self.encode_serial(text)
    def encode_serial(self,text):
        key=hashlib.sha256(text.encode()).hexdigest()
        with sqlite3.connect(self.db) as db:row=db.execute('SELECT vector FROM embeddings WHERE key=?',(key,)).fetchone()
        if row:
            cached=np.frombuffer(row[0],dtype=np.float64).copy()
            if cached.shape==(3072,) and np.isfinite(cached).all() and np.linalg.norm(cached)>0:
                self.stats['cache_hits']+=1;return cached
            np.save(self.folder/('invalid_embedding_'+key+'.npy'),cached)
        t=time.perf_counter();ids=self.tokenizer(text,add_special_tokens=True)['input_ids'];vectors=[]
        # Fixed segmentation if an unusually long graph summary exceeds 8k.
        if len(ids)>8192:self.stats['chunked_inputs']+=1
        with torch.inference_mode():
            for start in range(0,len(ids),8192):
                tensor=torch.tensor([ids[start:start+8192]],device='cuda');mask=torch.ones_like(tensor)
                hidden=self.network(input_ids=tensor,attention_mask=mask).last_hidden_state[0,-1,:3072]
                vector=torch.nn.functional.normalize(hidden.float(),dim=0)
                if not torch.isfinite(vector).all() or vector.norm()==0:
                    # Real pretrained inference in FP16 can overflow for some
                    # inputs. Retry the SAME weights/input with BF16 range;
                    # never replace a failed computation with a made-up vector.
                    np.save(self.folder/('fp16_nonfinite_'+key+f'_{start}.npy'),vector.cpu().numpy())
                    # Autocast changes operation precision, not model parameters
                    # or RoPE buffers. Disable its weight cache to fit one 8B
                    # model on the already rented 24GB GPU.
                    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                        hidden=self.network(input_ids=tensor,attention_mask=mask).last_hidden_state[0,-1,:3072]
                        vector=torch.nn.functional.normalize(hidden.float(),dim=0)
                        if not torch.isfinite(vector).all() or vector.norm()==0:raise ValueError('Actual BF16 model inference also nonfinite; no substitute allowed')
                    with (self.folder/'embedding_numeric_retries.jsonl').open('a') as log:
                        log.write(canonical({'input_sha256':key,'input_text':text,'chunk_start':start,'primary_dtype':'float16','retry_dtype':'bfloat16_autocast',
                            'same_original_weights':True,'weights_and_buffers_mutated':False,'actual_inference':True,'reason':'nonfinite FP16 activation','no_random_or_zero_replacement':True})+'\n')
                vectors.append(vector.cpu())
        vector=torch.nn.functional.normalize(torch.stack(vectors).mean(0),dim=0).double().numpy()
        if not np.isfinite(vector).all() or np.linalg.norm(vector)==0:raise ValueError('Invalid actual semantic vector; do not cache')
        with sqlite3.connect(self.db) as db:db.execute('INSERT OR REPLACE INTO embeddings VALUES(?,?)',(key,vector.tobytes()))
        self.stats['calls']+=1;self.stats['seconds']+=time.perf_counter()-t
        return vector
    def embed(self,text):return self(text).tolist()
    def embed_query(self,text):return self.embed(text)
    def embed_documents(self,texts):return [self.embed(text) for text in texts]

def converted(view):
    """Both methods see the same complete source prefix; no references accepted."""
    out=[]
    for i,f in enumerate(view.messages):
        if view.dataset.startswith('LOCOMO'):
            raw=f['source_session_time'];base=None
            for fmt in ('%I:%M %p on %d %B, %Y','%H:%M on %d %B, %Y','%d %B, %Y'):
                try:base=datetime.strptime(raw,fmt).replace(tzinfo=timezone.utc);break
                except ValueError:pass
            if base is None:raise ValueError('Unknown official LOCOMO session date format: '+raw)
            ts=(base+timedelta(microseconds=f['order'][1])).isoformat(timespec='microseconds')
            content=f['official_caption_rendering']
            content='[Verbatim HUMAN speaker '+f['speaker']+'; session wall-time '+raw+'; dia_id '+f['dia_id']+'] '+content
            role='user';name=f['speaker'];session=f['session_id']
        else:
            # A logical ordering clock, explicitly NOT a recovered calendar date.
            ts=(datetime(2000,1,1,tzinfo=timezone.utc)+timedelta(seconds=i)).isoformat()
            role=f['source_role'];name='User '+view.persona_scope if role!='assistant' else 'Assistant'
            content=f['content'];session='provided_context'
            if role=='system':role='user';content='[PROVIDED SYSTEM/PERSONA CONTEXT, original role=system; not a user utterance]\n'+content
            content='[source_order '+str(i)+'; source_role '+f['source_role']+'] '+content
        out.append({'role':role,'content':content,'created_at':ts,'session_id':session,'user_name':name,'assistant_name':'Assistant',
            'message_id':f['source_turn_id'],'user_id':view.persona_scope,'role_id':1,'source_frame':f})
    return out

class Ingestor:
    def __init__(self,api,encoder,folder):
        self.api=api;self.encoder=encoder;self.folder=Path(folder);self.folder.mkdir(exist_ok=True,parents=True)
        self.fn,self.prompt_hash=native_functions();self.llm=LLM(api,'memory_extraction')
    def extract(self,view):
        key=hashlib.sha256(canonical({'dataset':view.dataset,'revision':view.revision,'stream':view.stream_id,'persona':view.persona_scope,'cutoff':view.cutoff,
            'hashes':view.source_hashes,'model':self.api.model,'encoder':self.encoder.identity,'prompt':self.prompt_hash,'conversion':'lossless_transport_v1','seed':self.api.seed}).encode()).hexdigest()
        path=self.folder/(key+'.json')
        if path.exists():return [Memory(**m) for m in json.loads(path.read_text())]
        turns=converted(view);result=[];batches=[];block=[]
        for turn in turns:
            if block and (len(block)==16 or block[-1]['session_id']!=turn['session_id']):batches.append(block);block=[]
            block.append(turn)
        if block:batches.append(block)
        owners=sorted({f['speaker'] for f in view.messages}) if view.dataset.startswith('LOCOMO') else ['User '+view.persona_scope]
        for bidx,batch in enumerate(batches):
            bpath=self.folder/(key+f'.batch{bidx:04d}.json')
            if bpath.exists():result.extend(Memory(**m) for m in json.loads(bpath.read_text()));continue
            topics=self.fn['split_topics_from_chunk'](batch,self.llm,model_override=self.api.model)
            times=[t['created_at'] for t in batch];segments=[];used=set()
            try:
                lookup={datetime.fromisoformat(t):i for i,t in enumerate(times)}
                for topic in topics:
                    start=lookup[datetime.fromisoformat(topic['start_created_at'])];end=lookup[datetime.fromisoformat(topic['end_created_at'])]
                    if start>end or set(range(start,end+1))&used:raise ValueError('Invalid/overlapping native L0 topics')
                    segments.append(batch[start:end+1]);used.update(range(start,end+1))
            except (KeyError,ValueError,TypeError) as exc:
                # Model-produced boundaries cannot authorize future messages.
                # A complete observed batch is a legitimate native L0 summary
                # input. Regenerate neither the invalid split nor paid outputs.
                with (self.folder/'topic_plan_errors.jsonl').open('a',encoding='utf-8') as log:
                    log.write(canonical({'stream':view.stream_id,'batch':bidx,'returned_topics':topics,'observed_timestamps':times,
                        'error':str(exc),'repair':'real native summary/extraction of exactly the complete observed batch; deterministic segmentation compatibility'})+'\n')
                segments=[batch];used=set(range(len(batch)))
            # Native topic output may leave gaps. Send each uncovered source
            # segment through the same REAL summary/extraction function.
            gap=[]
            for i,t in enumerate(batch):
                if i not in used:gap.append(t)
                elif gap:segments.append(gap);gap=[]
            if gap:segments.append(gap)
            segments.sort(key=lambda s:s[0]['created_at']);batch_memories=[]
            for sidx,segment in enumerate(segments):
                doc=self.fn['generate_l0_summary'](segment,view.persona_scope,1,segment[0]['created_at'],self.llm,model_override=self.api.model)
                if not doc or not doc.get('core_fact'):raise ValueError('Native L0 summary failed; no silent skip')
                observed=segment[-1]['created_at'];source_ids=[t['message_id'] for t in segment]
                prompt='''Extract atomic, source-grounded memory claims from the provided observed dialogue and L0 summary. Return JSON {"claims":[{"text":"a self-contained factual sentence including speaker and relevant time/caption", "entity":"canonical named entity", "relation":"canonical stable relation", "value":"claim value", "owner":"exact permitted human owner or Shared", "explicit_change":false, "withdrawal":false, "source_turn_ids":["exact observed message id"],"conclusion_indices":[0]}]}. conclusion_indices are zero-based indices in the supplied L0 conclusions array that genuinely support this claim and belong to the same human owner; use [] if none. Preserve all material facts and preference changes; never invent facts. Each claim concerns one entity/relation/value. Explicit_change is true only for an explicitly changed/corrected/revoked preference, not an ordinary assertion. Withdrawal means explicit revocation without replacement. For two humans, never treat either as an AI or transfer one person's traits to the other. Provided system persona is input context; assistant statements alone cannot establish a user's personal trait. Include source timing information verbatim; do not interpret logical clocks as calendar dates. Use Shared only for context not owned by a human. No QA or target answers are provided. Permitted owners: '''+canonical(owners)+'.\nSource: '+canonical([{'id':t['message_id'],'content':t['content'],'name':t['user_name'],'source_role':t['source_frame']['source_role']} for t in segment])+'\nL0: '+canonical(doc)
                response=self.api.call('claim_extraction',[{'role':'user','content':prompt}],json_mode=True,max_tokens=4096)
                claims=parse_json(response['choices'][0]['message']['content'])['claims']
                for cidx,claim in enumerate(claims):
                    if claim['owner'] not in owners+['Shared'] or not set(claim['source_turn_ids'])<=set(source_ids) or not claim['source_turn_ids']:raise ValueError('Unscoped/unobserved claim evidence')
                    if type(claim['explicit_change']) is not bool or type(claim['withdrawal']) is not bool:raise ValueError('Invalid explicit change flags')
                    owner=claim['owner'];mid=hashlib.sha256(canonical({'revision':view.revision,'stream':view.stream_id,'source_ids':source_ids,'claim':claim}).encode()).hexdigest()[:32]
                    indices=claim.get('conclusion_indices',[])
                    if any(type(n) is not int or not 0<=n<len(doc.get('conclusions',[])) for n in indices):raise ValueError('Invalid conclusion provenance index')
                    source={**doc,'core_fact':claim['text'],'conclusions':[doc['conclusions'][n] for n in indices],'observed_source_ids':claim['source_turn_ids'],'raw_owner':owner,
                        'persistence_window_id':view.stream_id+':'+(segment[0]['session_id'] if view.dataset.startswith('LOCOMO') else 'source_batch_'+str(bidx))}
                    # Atomic claims preserve original L0 summary as provenance;
                    # unsplit conclusions are not attached to unrelated claims.
                    memory=Memory(mid,owner,claim['text'],self.encoder(claim['text']).tolist(),claim['entity'],claim['relation'],
                        '__revoked__' if claim['withdrawal'] else str(claim['value']),observed,observed,evidence_ids=tuple(claim['source_turn_ids']),
                        conflict_flag=claim['explicit_change'] or claim['withdrawal'],source_document=source)
                    batch_memories.append(memory)
            bpath.write_text(json.dumps([m.dict() for m in batch_memories],ensure_ascii=False),encoding='utf-8');result.extend(batch_memories)
            print(canonical({'stage':'extraction','stream':view.stream_id,'batch':bidx+1,'of':len(batches),'claims':len(batch_memories),'budget_upper':self.api.summary()['cost_upper_usd']}),flush=True)
        result.sort(key=lambda m:(m.observed_time,m.memory_id))
        path.write_text(json.dumps([m.dict() for m in result],ensure_ascii=False),encoding='utf-8')
        return result
