import torch
import json
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from .operations import Plan

def evidence_plans(memory,records,partition,z,*,graph_signal=True,summary_ids=(),stability=0.,summary_encoder=None):
    """Only current/past memory fields accepted; no QA/target answers argument exists."""
    similar=[]
    archived=list(records)
    records=[r for r in archived if not r.tombstone]
    for r in records:
        if r.user_id!=memory.user_id:continue
        cosine=float(torch.nn.functional.cosine_similarity(torch.tensor(memory.embedding),torch.tensor(r.embedding),dim=0))
        if (r.entity,r.relation)==(memory.entity,memory.relation):similar.append((cosine,r))
    # Explicit corrections address the latest claim, not an older but more
    # lexically similar version. Repeated evidence may use cosine ordering.
    similar.sort(key=lambda p:((p[1].slot=='personalized',datetime.fromisoformat(p[1].valid_time),p[0],p[1].memory_id) if memory.conflict_flag else (p[0],datetime.fromisoformat(p[1].valid_time),p[1].memory_id)),reverse=True)
    target=similar[0][1] if similar else None;sim=similar[0][0] if similar and graph_signal else 0.
    norm=float(z.square().sum())+1e-12;ps=float(partition.protected(z).square().sum())/norm;pc=float(partition.contextual(z).square().sum())/norm
    plans={}
    def add(action,primitive,reason,target=None,mode='',evidence=()):
        plans[action]=Plan(memory.memory_id+':'+action,action,primitive,memory,target.memory_id if target else None,mode,target.version if target else None,tuple(evidence),reason)
    add('Keep','DISCARD','incoming withheld; existing state unchanged',mode='incoming_only')
    add('Add','INSERT','new observed memory')
    chosen='Add'
    if target:
        current=datetime.fromisoformat(memory.valid_time)>=datetime.fromisoformat(target.valid_time)
        explicit=memory.conflict_flag
        same=memory.value==target.value
        if current and explicit and memory.value=='__revoked__':
            add('Delete','DISCARD','explicit observed revocation',target,'tombstone',(memory.memory_id,));chosen='Delete'
        elif current and explicit and not same:
            add('Update','UPDATE','explicit newer correction',target,evidence=(memory.memory_id,));chosen='Update'
        elif current and explicit and target.slot=='personalized':
            add('Demote','UPDATE','explicit withdrawal of stable authority',target,evidence=(memory.memory_id,));chosen='Demote'
        elif same and current and (not graph_signal or sim>=.75):
            add('Merge','MERGE','same structured claim with compatible time',target,evidence=(memory.memory_id,));chosen='Keep' if memory.text==target.text else 'Merge'
            window=(memory.source_document or {}).get('persistence_window_id')
            if window is not None and window not in target.support_windows:chosen='Merge'
            if ps>.5 and target.slot!='personalized' and len(set(target.support_windows))>=3:
                add('Promote','UPDATE','protected energy and multiple prior evidence IDs',target,evidence=(memory.memory_id,));chosen='Promote'
    if memory.value=='__revoked__':
        plans.pop('Add',None)
        if chosen=='Add':chosen='Keep'
    # Current factual validity is a separate clock from statistical persistence.
    # An explicitly reasserted known profile can reopen its revoked version;
    # a newly encountered trait still needs ordinary persistence evidence.
    revoked=[r for r in archived if r.tombstone and (r.user_id,r.entity,r.relation)==(memory.user_id,memory.entity,memory.relation)]
    if memory.conflict_flag and memory.value!='__revoked__' and revoked:
        old=max(revoked,key=lambda r:datetime.fromisoformat(r.valid_time))
        newer_active_profile=any(r.user_id==memory.user_id and (r.entity,r.relation)==(memory.entity,memory.relation) and r.slot=='personalized' and datetime.fromisoformat(r.valid_time)>=datetime.fromisoformat(old.valid_time) for r in records)
        if not newer_active_profile and datetime.fromisoformat(memory.valid_time)>datetime.fromisoformat(old.valid_time):
            add('Update','UPDATE','explicit_reinstatement_v1: newer observed assertion reopens revoked profile',old,'reinstate_explicit',(memory.memory_id,))
            chosen='Update'
    # Verified lifecycle corrections are integrity constraints, not a choice to
    # retain an obsolete fact until a latent score crosses a threshold.
    lifecycle=chosen in ('Update','Delete') and memory.conflict_flag
    if lifecycle:plans={chosen:plans[chosen]}
    if summary_ids:
        ids={r.memory_id for r in records if r.user_id==memory.user_id}
        if not set(summary_ids)<=ids or len(set(summary_ids))<2:raise ValueError('Summary requires existing scoped evidence')
        add('Summary','INSERT','explicit aggregate evidence list',evidence=summary_ids);chosen='Summary'
    elif summary_encoder is not None and not memory.conflict_flag and any(
        r.user_id==memory.user_id and r.memory_id==memory.memory_id and
        (r.entity,r.relation,r.value,r.text)==(memory.entity,memory.relation,memory.value,memory.text) and
        set(memory.evidence_ids)<=set(r.evidence_ids) for r in records):
        # An aggregate of OLD records is maintenance, not a replacement for an
        # unseen incoming observation. Previously this branch self-labelled
        # Summary after three unrelated relations and silently omitted every
        # subsequent new input from canonical L0. Only already committed input
        # may trigger this derived maintenance proposal; explicitly supplied
        # aggregates above still require their own validated evidence list.
        # Derived causal summary proposal: three distinct, non-conflicting
        # relations about the same entity, supported on multiple observed days.
        groups={}
        for record in records:
            if record.user_id==memory.user_id and record.entity==memory.entity and record.slot!='summary' and datetime.fromisoformat(record.observed_time)<=datetime.fromisoformat(memory.observed_time):
                groups.setdefault(record.relation,[]).append(record)
        coherent=[max(group,key=lambda r:datetime.fromisoformat(r.valid_time)) for group in groups.values() if len({r.value for r in group})==1]
        days={w for r in coherent for w in r.support_windows}
        if len(coherent)>=3 and len(days)>=2:
            coherent.sort(key=lambda r:r.relation)
            ids=tuple(r.memory_id for r in coherent)
            text='Summary of observed evidence:\n'+'\n'.join(r.text for r in coherent)
            source=deepcopy(memory.source_document)
            if source is not None:source.update(core_fact=text,conclusions=[],observed_source_ids=sorted({i for r in coherent for i in (r.source_document or {}).get('observed_source_ids',[])}))
            summary=replace(memory,memory_id=memory.memory_id+':summary',text=text,embedding=summary_encoder(text).tolist(),
                relation='summary_of',value=json.dumps({r.relation:r.value for r in coherent},sort_keys=True),
                slot='summary',evidence_ids=ids,source_document=source)
            plans['Summary']=Plan(memory.memory_id+':Summary','Summary','INSERT',summary,evidence_ids=ids,
                reason='derived evidence_union_summary_v1: >=3 coherent relations across >=2 UTC dates')
            chosen='Summary'
    activation=len(set(target.support_windows)) if target else 0
    aux=[ps,pc,sim,float(stability),float(memory.conflict_flag),activation/(activation+1)]
    return chosen,plans,aux
