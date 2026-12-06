import torch
from torch.nn import functional as F

def objectives(model,embeddings,*,positive_pairs=(),labels=None,graph=None,align_indices=None,align_text=None,text_labels=None):
    z=model(embeddings)
    values={'rec':((model.decoder(z)-embeddings).square().sum(-1)/(embeddings.square().sum(-1)+1e-12)).mean(),
        'orth':(model.Q.T@model.Q-torch.eye(model.Q.shape[1],dtype=z.dtype)).square().sum()}
    values['cons']=torch.stack([1-F.cosine_similarity(z[i],z[j],dim=0) for i,j in positive_pairs]).mean() if positive_pairs else None
    values['cls']=F.cross_entropy(model.classifier(z),labels) if labels is not None else None
    aligned_z=model(align_text) if align_text is not None else z if align_indices is None else z[align_indices]
    values['align']=(1-F.cosine_similarity(aligned_z,model(graph),dim=-1)).mean() if graph is not None else None
    values['text']=F.cross_entropy(model.text_head(z),text_labels) if text_labels is not None else None
    return values

def optimize(model,opt,embeddings,weights,**targets):
    values=objectives(model,embeddings,**targets)
    terms={n:v for n,v in values.items() if v is not None and weights.get(n,1)!=0}
    if not terms:raise ValueError('No defined active objective')
    norms={}
    for name,value in terms.items():
        gradients=torch.autograd.grad(value,tuple(model.parameters()),retain_graph=True,allow_unused=True)
        norms[name]=sum(float(g.detach().square().sum()) for g in gradients if g is not None)**.5
    old={n:p.detach().clone() for n,p in model.named_parameters()}
    opt.zero_grad();sum(weights.get(n,1)*v for n,v in terms.items()).backward();opt.step()
    return {'losses':{n:None if v is None else float(v.detach()) for n,v in values.items()},'gradient_norms':norms,
        'updated_parameters':{n:float((p.detach()-old[n]).norm()) for n,p in model.named_parameters()},
        'undefined_terms':[n for n,v in values.items() if v is None],'active_terms':list(terms)}
