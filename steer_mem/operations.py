from dataclasses import dataclass,asdict,replace
from datetime import datetime,timezone
from .policy import ACTIONS

@dataclass(frozen=True)
class Memory:
    memory_id:str
    user_id:str
    text:str
    embedding:list
    entity:str
    relation:str
    value:str
    valid_time:str
    observed_time:str
    evidence_ids:tuple=()
    slot:str='episodic'
    version:int=1
    tombstone:bool=False
    conflict_flag:bool=False
    support_windows:tuple=()
    source_document:dict|None=None
    def __post_init__(self):
        if not self.memory_id or not self.user_id or not self.text:raise ValueError('Missing record identity')
        for t in (self.valid_time,self.observed_time):
            if datetime.fromisoformat(t).tzinfo is None:raise ValueError('Timezone required')
    def dict(self):return asdict(self)

@dataclass(frozen=True)
class Plan:
    tx_id:str
    action:str
    primitive:str
    incoming:Memory
    target_id:str|None=None
    mode:str=''
    expected_version:int|None=None
    evidence_ids:tuple=()
    reason:str=''
    def __post_init__(self):
        mapping={'Keep':'DISCARD','Add':'INSERT','Update':'UPDATE','Merge':'MERGE','Delete':'DISCARD','Summary':'UPDATE' if self.target_id else 'INSERT','Promote':'UPDATE','Demote':'UPDATE'}
        if self.action not in ACTIONS or mapping[self.action]!=self.primitive:raise ValueError('Action/primitive mismatch')
        if self.action not in ('Add','Keep','Summary') and not self.target_id:raise ValueError('Explicit target required')
        if self.action=='Keep' and (self.mode!='incoming_only' or self.target_id):raise ValueError('Keep cannot delete existing')
        if self.action=='Delete' and (self.mode!='tombstone' or not self.evidence_ids):raise ValueError('Deletion needs explicit evidence')

def transition(plan,target):
    """Pure versioned state transition, independent of storage side effects."""
    if plan.action=='Keep':return None
    incoming=plan.incoming
    if target:
        if target.user_id!=incoming.user_id or target.memory_id!=plan.target_id:raise ValueError('Cross-user or wrong target')
        if target.version!=plan.expected_version:raise ValueError('Stale target version')
        if target.tombstone and not (plan.action=='Update' and plan.mode=='reinstate_explicit' and incoming.conflict_flag and incoming.value!='__revoked__' and plan.evidence_ids):
            raise ValueError('Revoked target requires explicit newer reinstatement evidence')
        if datetime.fromisoformat(incoming.valid_time)<datetime.fromisoformat(target.valid_time):raise ValueError('Older evidence cannot supersede newer state')
    elif plan.target_id:raise ValueError('Missing target')
    base=target or incoming
    evidence=tuple(dict.fromkeys((*base.evidence_ids,*plan.evidence_ids,incoming.memory_id)))
    window=datetime.fromisoformat(incoming.valid_time).astimezone(timezone.utc).date().isoformat()
    if incoming.source_document and incoming.source_document.get('persistence_window_id'):
        window=incoming.source_document['persistence_window_id']
    previous_windows=base.support_windows if plan.action not in ('Update','Delete') else ()
    windows=tuple(dict.fromkeys((*previous_windows,window)))
    common=dict(version=base.version+1 if target else 1,evidence_ids=evidence,observed_time=incoming.observed_time,valid_time=incoming.valid_time,conflict_flag=incoming.conflict_flag,support_windows=windows)
    if plan.action in ('Add','Update'):
        return replace(incoming,memory_id=base.memory_id,slot=target.slot if target else incoming.slot,tombstone=False,**common)
    if plan.action=='Merge':
        if (target.entity,target.relation,target.value)!=(incoming.entity,incoming.relation,incoming.value):raise ValueError('Merge only verified compatible claims')
        # Preserve canonical text/vector; all incoming wording is retained in the plan ledger.
        return replace(target,**common)
    if plan.action=='Delete':return replace(target,tombstone=True,**common)
    if plan.action=='Summary':return replace(incoming,memory_id=base.memory_id,slot='summary',**common)
    if plan.action in ('Promote','Demote'):return replace(target,slot='personalized' if plan.action=='Promote' else 'contextual',**common)
    raise ValueError('Unimplemented operation')
