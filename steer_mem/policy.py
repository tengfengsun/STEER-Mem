import torch
from torch import nn
from .projection import constrained_step
ACTIONS=('Keep','Add','Update','Merge','Delete','Summary','Promote','Demote')

class Policy(nn.Module):
    def __init__(self,d,hidden=32,projected_input=True):
        super().__init__();self.d=d;self.projected_input=projected_input
        self.first=nn.Linear(3*d+6,hidden,dtype=torch.float64)
        self.last=nn.Linear(hidden,8,dtype=torch.float64);self.steps=0
    def features(self,z,part,aux):
        z=part.represent(z)
        zs=part.protected(z) if self.projected_input else torch.zeros_like(z)
        zc=part.complement(z) if self.projected_input else torch.zeros_like(z)
        return torch.cat((z,zs,zc,torch.as_tensor(aux,dtype=z.dtype)),dim=-1)
    def forward(self,x):return self.last(torch.tanh(self.first(x)))
    def inventory(self):
        return [{'name':n,'shape':list(p.shape),'projected_blocks':[[0,self.d],[self.d,2*self.d],[2*self.d,3*self.d]] if n=='first.weight' else []} for n,p in self.named_parameters()]
    def learn(self,x,label,U,opt,project=True,audit=None):
        opt.zero_grad();loss=nn.functional.cross_entropy(self(x).unsqueeze(0),torch.tensor([label]))
        loss.backward();record=constrained_step(opt,self.first.weight,U,[(i*self.d,(i+1)*self.d) for i in range(3)],project,audit)
        self.steps+=1;record.update(loss=float(loss.detach()),step=self.steps);return record
    def choose(self,x,allowed):
        if not self.steps:raise RuntimeError('Untrained policy cannot execute random initial decisions')
        logits=self(x).detach();mask=torch.tensor([a in allowed for a in ACTIONS])
        if not mask.any():raise ValueError('No supported action')
        return ACTIONS[int(logits.masked_fill(~mask,-torch.inf).argmax())],logits.tolist()
