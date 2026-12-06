"""Revised policy-only layerwise constraints. Not historical STEER Full.

Frozen semantic probes, not whole-space or encoder invariance. No paid API.
This module lives outside core source so an ongoing frozen run is unaffected.
"""
from pathlib import Path
import hashlib,os,torch
from steer_mem.policy import Policy

REVISION='layerwise_policy_anchor_null_v1'

def orthogonal_span(x):
    if x.ndim!=2 or not torch.isfinite(x).all():raise ValueError('Invalid activation matrix')
    if x.shape[1]==0:return x.clone()
    u,s,_=torch.linalg.svd(x,full_matrices=False)
    tolerance=torch.finfo(x.dtype).eps*max(x.shape)*float(s[0]) if len(s) else 0.
    return u[:,s>tolerance]

def augmented(layer):return torch.cat((layer.weight.detach(),layer.bias.detach()[:,None]),dim=1)

def layerwise_delta_step(optimizer,layers,bases,enabled=True,audit=None):
    expected={id(p) for layer in layers for p in layer.parameters()}
    actual={id(p) for group in optimizer.param_groups for p in group['params']}
    if expected!=actual:raise ValueError('Optimizer must cover exactly both policy affine layers, including biases')
    old=[augmented(layer).clone() for layer in layers]
    for w,b in zip(old,bases):
        if b.shape[0]!=w.shape[1]:raise ValueError('Layer activation basis dimension mismatch')
        if b.device!=w.device or b.dtype!=w.dtype:raise ValueError('Basis device/dtype mismatch')
        if not torch.allclose(b.T@b,torch.eye(b.shape[1],dtype=b.dtype,device=b.device),atol=1e-10,rtol=1e-10):raise ValueError('Protection basis is not orthonormal')
    optimizer.step()  # Candidate includes all AdamW momentum and weight decay.
    records=[];tensors=[]
    with torch.no_grad():
        for index,(layer,b,before) in enumerate(zip(layers,bases,old)):
            candidate=augmented(layer)-before
            delta=candidate-(candidate@b)@b.T if enabled and b.shape[1] else candidate
            if enabled and b.shape[1]:
                value=before+delta;layer.weight.copy_(value[:,:-1]);layer.bias.copy_(value[:,-1])
            realized=augmented(layer)-before
            records.append({'layer':index,'augmented_shape':list(before.shape),'protected_rank':b.shape[1],
                'input_null_dimension':b.shape[0]-b.shape[1],'candidate_update_norm':float(candidate.norm()),
                'actual_update_norm':float(realized.norm()),'candidate_constraint_residual':float((candidate@b).norm()),
                'constraint_residual':float((realized@b).norm())})
            if audit is not None:tensors.append({'layer':index,'before':before,'candidate_delta':candidate.clone(),'actual_delta':realized.clone(),'protected_basis':b.clone()})
    if audit is not None:audit({'revision':REVISION,'layers':tensors})
    return records

class LayerwisePolicy(Policy):
    revision=REVISION
    def protection(self,U):
        d=self.d;q=3*d+6;h=self.first.out_features;s=U.shape[1]
        if U.shape[0]!=d or not torch.isfinite(U).all():raise ValueError('Wrong semantic stable basis')
        if not torch.allclose(U.T@U,torch.eye(s,dtype=U.dtype,device=U.device),atol=1e-10,rtol=1e-10):raise ValueError('Nonorthogonal semantic basis')
        if not self.projected_input:raise ValueError('Revision requires the explicitly defined projected input features')
        if s==0:return [U.new_zeros(q+1,0),U.new_zeros(h+1,0)],U.new_zeros(q,0)
        # Retain original three independent d-column constraints and fix b1.
        B0=U.new_zeros(q+1,3*s+1)
        for j in range(3):B0[j*d:(j+1)*d,j*s:(j+1)*s]=U
        B0[-1,-1]=1.
        # Feasible semantic probes: z=0,+u_j,-u_j with auxiliary features fixed at zero.
        plus=torch.cat((U,U,torch.zeros_like(U),U.new_zeros(6,s)),dim=0)
        X=torch.cat((U.new_zeros(q,1),plus,-plus),dim=1)
        with torch.no_grad():
            H=torch.tanh(self.first(X.T)).T
            B1=orthogonal_span(torch.cat((H,U.new_ones(1,H.shape[1])),dim=0))
        return [B0,B1],X
    def learn(self,x,label,U,opt,project=True,audit=None):
        with torch.no_grad():
            bases,probes=self.protection(U)
            before=self(probes.T).detach().clone() if probes.shape[1] else None
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(self(x).unsqueeze(0),torch.tensor([label],device=x.device))
        loss.backward();layers=layerwise_delta_step(opt,[self.first,self.last],bases,project,audit)
        with torch.no_grad():after=self(probes.T) if probes.shape[1] else None
        self.steps+=1
        return {'revision':REVISION,'loss':float(loss.detach()),'step':self.steps,'protected_rank':U.shape[1],
            'constraint_residual':max(r['constraint_residual'] for r in layers),'layers':layers,
            'probe_count':probes.shape[1],'protected_probe_logit_change':float((after-before).norm()) if before is not None else None,
            'scope':'Both policy affine layers; selected semantic probes only; auxiliary first-layer columns and representation module unprotected'}
    def inventory(self):
        return {'revision':REVISION,'parameters':[{'name':n,'shape':list(p.shape)} for n,p in self.named_parameters()],
            'first_augmented_shape':[self.first.out_features,3*self.d+7],
            'last_augmented_shape':[8,self.first.out_features+1],
            'first_auxiliary_columns':'3d:3d+6 remain free because all semantic probes have zero auxiliary coordinates',
            'encoder_and_representation':'outside this policy-only constraint'}

def implementation_identity():return {'revision':REVISION,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

def _convert(engine):
    # Constructing an equivalent module must not advance the experiment RNG.
    rng=torch.get_rng_state()
    try:new=LayerwisePolicy(engine.policy.d,engine.policy.first.out_features,engine.policy.projected_input)
    finally:torch.set_rng_state(rng)
    new.load_state_dict(engine.policy.state_dict());new.steps=engine.policy.steps
    optimizer=torch.optim.AdamW(new.parameters(),lr=.02,weight_decay=.01);optimizer.load_state_dict(engine.optimizer.state_dict())
    engine.policy=new;engine.optimizer=optimizer;engine.projection_revision=implementation_identity()
    return engine

def make_engine(*args,**kwargs):
    from steer_mem.engine import Engine
    return _convert(Engine(*args,**kwargs))

def save_revision_checkpoint(engine,path):
    from steer_mem.checkpoint import save
    if not isinstance(engine.policy,LayerwisePolicy):raise ValueError('Wrong policy revision')
    save(engine,path)
    payload=torch.load(path,map_location='cpu',weights_only=True);payload['projection_revision']=implementation_identity()
    path=Path(path);temporary=path.with_suffix(path.suffix+'.revision.tmp')
    with temporary.open('wb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)

def restore_revision_checkpoint(engine,path):
    from steer_mem.checkpoint import restore
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('projection_revision')!=implementation_identity():raise ValueError('Explicit revision/source migration required; historical or different-revision checkpoint refused')
    restore(engine,path);return _convert(engine)
