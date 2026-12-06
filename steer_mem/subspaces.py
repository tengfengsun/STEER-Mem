import torch

class Partition:
    def __init__(self,U,S,low=.15,high=.45,*,no_residual=False):
        if not low<high:raise ValueError('Threshold ordering')
        if not torch.allclose(U.T@U,torch.eye(U.shape[1],dtype=U.dtype),atol=1e-8):raise ValueError('Nonorthogonal basis')
        known=torch.isfinite(S)
        self.U=U;self.stable=U[:,known&(S>high)]
        self.context=U[:,known&(S>low)&(S<=high)]
        self.residual=U[:,~known|(S<=low)]
        self.unknown_dimension=U.shape[0]-U.shape[1]
        self.no_residual=no_residual
    def protected(self,v):return (v@self.stable)@self.stable.T
    def complement(self,v):return v-self.protected(v)
    def contextual(self,v):return (v@self.context)@self.context.T
    def represent(self,v):
        if self.no_residual:return v-(v@self.residual)@self.residual.T
        return v
    def matrix(self):return self.stable@self.stable.T
