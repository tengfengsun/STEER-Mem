import torch

def window_persistence_v1(U,values,trace,windows,history,*,W=4,rho=.05,alpha=.2,beta=.6,gamma=.2):
    values=values.to(dtype=U.dtype,device=U.device)
    E=values.clamp_min(0)/(trace+1e-12)
    C=torch.zeros_like(E);D=torch.full_like(E,float('nan'))
    for block in windows[-W:]:
        X=torch.stack(block).to(U)
        q=(X@U).square().mean(0)/(X.square().sum(1).mean()+1e-12)
        C+=(q>=rho).to(E.dtype)/W
    ready=len(windows)>=W and len(history)>=W
    if ready:
        recent=history[-W:]
        reliability=torch.tensor([h[1] for h in recent],dtype=torch.bool,device=U.device).all(0)
        changes=torch.stack([1-(a[0]*b[0]).sum(0).abs().clamp(0,1) for a,b in zip(recent,recent[1:])])
        D[reliability]=changes.mean(0)[reliability]
    S=alpha*E+beta*C-gamma*D
    return dict(E=E,C=C,D=D,S=S,ready=ready)
