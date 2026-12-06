"""Committed-step local checkpoint. Safe tensor loading, no silent DB rollback."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import os
import torch
from .provenance import source_identity
from .tracker import Tracker
from .trainer import Trainer
from .subspaces import Partition

def save(engine,path):
    if engine.failed or engine.scope is None:raise RuntimeError('Checkpoint only a successfully committed stream')
    tracker={k:v for k,v in vars(engine.tracker).items() if k not in ('c','partition')}
    trainer={k:v for k,v in vars(engine.trainer).items() if k not in ('model','config','optimizer')}
    state={'format':1,'encoder':engine.encoder.identity,'config':asdict(engine.config),'scope':engine.scope,
        'code':source_identity()['executed_source_sha256'],'store_signature':engine.store.checkpoint_signature(engine.scope),
        'model':engine.model.state_dict(),'policy':engine.policy.state_dict(),'policy_steps':engine.policy.steps,
        'policy_optimizer':engine.optimizer.state_dict(),'representation_optimizer':None if engine.trainer.optimizer is None else engine.trainer.optimizer.state_dict(),
        'tracker':tracker,'trainer':trainer,'n':engine.n,'last_observed':engine.last_observed,'records':engine.records,'trace':engine.trace,
        'options':{k:getattr(engine,k) for k in ('rule_only','no_projection','frozen_after','graph_signal','service_kind','disabled_actions')},
        'projected_input':engine.policy.projected_input,'rng_state':torch.get_rng_state()}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as f:
        torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)

def restore(engine,path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['format']!=1 or state['encoder']!=engine.encoder.identity or state['config']!=asdict(engine.config):raise ValueError('Checkpoint encoder/config mismatch')
    if state['code']!=source_identity()['executed_source_sha256']:raise ValueError('Code changed since checkpoint')
    if state['store_signature']!=engine.store.checkpoint_signature(state['scope']):raise ValueError('Store changed; explicit reconciliation required')
    if state['options']!={k:getattr(engine,k) for k in state['options']} or state['projected_input']!=engine.policy.projected_input:raise ValueError('Ablation/runtime option mismatch')
    model=deepcopy(engine.model);policy=deepcopy(engine.policy)
    model.load_state_dict(state['model']);policy.load_state_dict(state['policy']);policy.steps=state['policy_steps']
    trainer=Trainer(model,engine.config,state['trainer']['weights']);vars(trainer).update(state['trainer'])
    if (trainer.optimizer is None)!=(state['representation_optimizer'] is None):raise ValueError('Representation mode mismatch')
    if trainer.optimizer is not None:trainer.optimizer.load_state_dict(state['representation_optimizer'])
    optimizer=torch.optim.AdamW(policy.parameters(),lr=.02,weight_decay=.01);optimizer.load_state_dict(state['policy_optimizer'])
    tracker=Tracker(engine.config);vars(tracker).update(state['tracker'])
    tracker.partition=Partition(tracker.U,tracker.scores['S'],engine.config.low,engine.config.high,no_residual=engine.config.no_residual)
    engine.model,engine.policy,engine.trainer,engine.optimizer,engine.tracker=model,policy,trainer,optimizer,tracker
    engine.n=state['n'];engine.scope=state['scope'];engine.last_observed=state['last_observed']
    engine.records=state['records'];engine.trace=state['trace'];engine.failed=False
    torch.set_rng_state(state['rng_state'])
