import torch
from scipy.optimize import linear_sum_assignment

def match(previous,current,values,previous_values=None,gap=1e-5,min_confidence=0.5):
    """Hungarian maximum absolute dot matching; no false certainty on degeneracy."""
    if previous is None or previous.shape[1]!=current.shape[1]:
        return current,values,{'confidence':[0.]*current.shape[1],'reliable':[False]*current.shape[1],'distance':None}
    similarity=(previous.T@current).abs()
    rows,cols=linear_sum_assignment(-similarity.cpu().numpy())
    order=torch.as_tensor(cols,dtype=torch.long)
    aligned=current[:,order].clone(); values=values[order]
    dots=(previous*aligned).sum(0)
    aligned*=torch.where(dots<0,-1.,1.)
    reliable=dots.abs()>=min_confidence
    for spectrum in (values,previous_values):
        if spectrum is None:continue
        for j in range(len(spectrum)):
            distances=(spectrum-spectrum[j]).abs();distances[j]=float('inf')
            if distances.min()<gap*max(float(spectrum.abs().max()),1e-12): reliable[j]=False
    singular=torch.linalg.svdvals(previous.T@aligned).clamp(0,1)
    info={'confidence':dots.abs().tolist(),'reliable':reliable.tolist(),
          'principal_angles':torch.acos(singular).tolist(),
          'distance':float((2*len(singular)-2*singular.square().sum()).clamp_min(0).sqrt())}
    return aligned,values,info
