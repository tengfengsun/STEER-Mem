import torch

def constrained_step(optimizer,weight,U,blocks,enabled=True,audit=None):
    """Project actual optimizer delta, including momentum and weight decay."""
    if not torch.allclose(U.T@U,torch.eye(U.shape[1],dtype=U.dtype),atol=1e-8):raise ValueError('Nonorthogonal protection')
    old=weight.detach().clone();optimizer.step()
    candidate=weight.detach()-old
    candidate_residual=max((float((candidate[:,a:b]@U).norm()) for a,b in blocks),default=0.)
    with torch.no_grad():
        for start,end in blocks:
            delta=weight[:,start:end]-old[:,start:end]
            if enabled:delta=delta-(delta@U)@U.T
            weight[:,start:end].copy_(old[:,start:end]+delta)
        residual=max((float(((weight[:,a:b]-old[:,a:b])@U).norm()) for a,b in blocks),default=0.)
    if audit is not None:audit({'before':old,'raw_gradient':None if weight.grad is None else weight.grad.detach().clone(),
        'candidate_delta':candidate,'actual_delta':weight.detach().clone()-old,'protected_basis':U.detach().clone()})
    return {'constraint_residual':residual,'candidate_constraint_residual':candidate_residual,
        'candidate_update_norm':float(candidate.norm()),'actual_update_norm':float((weight.detach()-old).norm()),
        'raw_gradient_norm':None if weight.grad is None else float(weight.grad.norm()),
        'projected_gradient_residual':None if weight.grad is None else max((float(((weight.grad[:,a:b]-(weight.grad[:,a:b]@U)@U.T)@U).norm()) for a,b in blocks),default=0.),
        'protected_rank':U.shape[1],'saturated':U.shape[0]==U.shape[1]}
