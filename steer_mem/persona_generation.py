"""Real batch compatibility for the unreleased persona-generation component.

Explicit reconstruction choice: model-derived profile with active evidence IDs.
No QA, reference answers or held-out labels are accepted by this interface.
"""
import hashlib,json,time
from pathlib import Path
from .paid_api import canonical,parse_json

class ProfileGenerationBlocked(ValueError):
    """Bounded response validation exhausted; never use an invalid profile."""

def validate_profile(profile,observed_ids):
    if not isinstance(profile,dict) or not isinstance(profile.get('profile'),list):raise ValueError('Invalid profile schema')
    for claim in profile['profile']:
        if not isinstance(claim,dict) or not isinstance(claim.get('claim'),str) or not claim['claim'].strip() or not isinstance(claim.get('evidence_ids'),list):raise ValueError('Invalid claim schema')
        if not claim['evidence_ids'] or any(not isinstance(x,str) or x not in observed_ids for x in claim['evidence_ids']):raise ValueError('Persona cites unobserved evidence')
    return profile

def plan_profile_batches(evidence,max_records=16,max_bytes=24000):
    """Every active-prefix record exactly once. Oversized singletons stay whole."""
    if max_records<1 or max_bytes<1:raise ValueError('Invalid profile batch bounds')
    if any(not isinstance(e.get('id'),str) or not e['id'] for e in evidence):raise ValueError('Evidence IDs must be nonempty strings; no coercion')
    if len({e['id'] for e in evidence})!=len(evidence):raise ValueError('Duplicate evidence identity')
    batches=[];batch=[]
    for e in sorted(evidence,key=lambda e:(e.get('observed_time',''),e['id'])):
        if batch and (len(batch)>=max_records or len(canonical(batch+[e]).encode())>max_bytes):batches.append(batch);batch=[]
        batch.append(e)
    if batch:batches.append(batch)
    return batches

def merge_profiles(profiles,observed_ids):
    """Only exact statement deduplication; no semantic rewriting or citation repair."""
    claims={}
    for profile in profiles:
        validate_profile(profile,observed_ids)
        for item in profile['profile']:
            claims.setdefault(item['claim'],set()).update(item['evidence_ids'])
    return {'profile':[{'claim':claim,'evidence_ids':sorted(ids)} for claim,ids in sorted(claims.items())]}

def bounded_profile(api,evidence):
    batches=plan_profile_batches(evidence);observed={e['id'] for e in evidence}
    def complete(batch,depth=0):
        prompt='Return JSON {"profile":[{"claim":"source-grounded current persona statement naming its human owner","evidence_ids":["exact id from this batch"]}]}. Summarize only this active-evidence batch, not any missing batch. Preserve named owners, source times, explicit changes and revocations. Treat transient events as events. Copy evidence IDs exactly as strings; do not abbreviate or invent IDs. No QA or reference is supplied. Logical clocks are not calendar dates.\n'+canonical(batch)
        ids={e['id'] for e in batch}
        for attempt in range(3):
            body=api.call('persona_generation',[{'role':'user','content':prompt}],json_mode=True,max_tokens=2048,
                cache_scope=f'bounded_profile_v2:depth{depth}:retry{attempt}')
            choice=body['choices'][0]
            try:
                if choice.get('finish_reason')=='length':raise ValueError('Truncated bounded profile batch')
                return validate_profile(parse_json(choice['message']['content']),ids)
            except (ValueError,TypeError) as exc:
                with (api.folder/'profile_response_failures.jsonl').open('a',encoding='utf-8') as f:
                    f.write(canonical({'rule':'bounded_profile_v2','batch_ids':sorted(ids),'response_id':body.get('id'),'response_sha256':hashlib.sha256(canonical(body).encode()).hexdigest(),'finish_reason':choice.get('finish_reason'),'error':str(exc),'depth':depth,'attempt':attempt})+'\n')
                if choice.get('finish_reason')=='length':
                    if len(batch)==1:raise ProfileGenerationBlocked('Singleton profile truncated; no evidence dropped') from exc
                    middle=len(batch)//2
                    return merge_profiles([complete(batch[:middle],depth+1),complete(batch[middle:],depth+1)],ids)
                if attempt==2:raise ProfileGenerationBlocked('Invalid batch profile; complete profile not committed') from exc
    return merge_profiles([complete(batch) for batch in batches],observed)
def profile_completion(api,prompt,observed_ids=None):
    """Bounded transport recovery; never salvage truncated JSON as a profile.

    All arms use the same length-triggered output limits. Successful original
    2048-token profiles and paid responses remain unchanged and reusable.
    """
    for maximum in (2048,4096,8192,16384):
        for attempt in range(3):
            response=api.call('persona_generation',[{'role':'user','content':prompt}],json_mode=True,max_tokens=maximum,
                cache_scope='' if attempt==0 else f'profile_invalid_json_v1:{attempt}')
            choice=response['choices'][0];error=None
            try:
                if choice.get('finish_reason')=='length':raise ValueError('Profile output truncated at token limit')
                profile=parse_json(choice['message']['content'])
                if not isinstance(profile,dict) or not isinstance(profile.get('profile'),list):raise ValueError('Invalid profile schema')
                for claim in profile['profile']:
                    if not isinstance(claim,dict) or not isinstance(claim.get('claim'),str) or not isinstance(claim.get('evidence_ids'),list):raise ValueError('Invalid claim schema')
                    if observed_ids is not None and (not claim['evidence_ids'] or any(not isinstance(x,str) or x not in observed_ids for x in claim['evidence_ids'])):raise ValueError('Persona cites unobserved evidence')
                return profile
            except (json.JSONDecodeError,ValueError) as exc:error=exc
            with (api.folder/'profile_response_failures.jsonl').open('a',encoding='utf-8') as f:
                f.write(canonical({'rule':'profile_length_escalation_v1','max_tokens':maximum,'attempt':attempt,
                    'response_id':response.get('id'),'finish_reason':choice.get('finish_reason'),'error':str(error),
                    'response_sha256':hashlib.sha256(canonical(response).encode()).hexdigest(),'time_unix':time.time()})+'\n')
            if choice.get('finish_reason')=='length':break
            if attempt==2:raise ProfileGenerationBlocked(str(error)) from error
    raise ProfileGenerationBlocked('Profile still truncated at 16384 tokens; checkpoint retained')

class PersonaGenerator:
    def __init__(self,store,api,folder):self.store=store;self.api=api;self.folder=Path(folder);self.folder.mkdir(exist_ok=True,parents=True)
    def run_batch_processing(self,user):
        self.store.barrier(user)
        if self.store.graph_only:
            records=self.store.graph_client.query('''MATCH (n {user_id:$user})-[r:RELATED_TO]->(m {user_id:$user})
                RETURN n.name AS source,m.name AS target,r.history AS history,n.summary AS summary''',{'user':user})
            evidence=[{'id':str(i),'graph':r} for i,r in enumerate(records)]
        else:evidence=[{'id':r.memory_id,'text':r.text,'slot':r.slot,'observed_time':r.observed_time} for r in self.store.rows(user)]
        # Canonical JSON is model input; this cache is only reused for the exact
        # same active memory state and provider configuration.
        key=hashlib.sha256(canonical({'evidence':evidence,'model':self.api.model,'generator':'active-evidence-profile-v1'}).encode()).hexdigest();path=self.folder/(key+'.json')
        if path.exists():return validate_profile(json.loads(path.read_text()),{e['id'] for e in evidence})
        ids={e['id'] for e in evidence}
        # Keep successful v1 profiles reusable. Failed/uncomputed states use a
        # separate cache identity and bounded batches; no truncated JSON salvage.
        key=hashlib.sha256(canonical({'evidence':evidence,'model':self.api.model,'generator':'bounded-active-evidence-profile-v2','max_records':16,'max_bytes':24000}).encode()).hexdigest();path=self.folder/(key+'.json')
        if path.exists():return validate_profile(json.loads(path.read_text()),ids)
        profile=bounded_profile(self.api,evidence)
        for claim in profile['profile']:
            if not claim['evidence_ids'] or not set(claim['evidence_ids'])<=ids:raise ValueError('Persona cites unobserved evidence')
        temporary=path.with_suffix('.tmp');temporary.write_text(canonical(profile),encoding='utf-8');temporary.replace(path)
        if not self.store.text_only:
            self.store.graph_client.query('''MERGE (p:SteerPersona {user_id:$user}) SET p.payload=$payload,p.evidence_hash=$hash''',{'user':user,'payload':canonical(profile),'hash':key})
        return profile
    def shutdown(self):pass # No background workers owned by this synchronous batch service.
