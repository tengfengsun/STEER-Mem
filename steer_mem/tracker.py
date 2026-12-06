from dataclasses import dataclass
import time,torch
from .matching import match
from .scores import window_persistence_v1
from .subspaces import Partition

@dataclass
class TrackerConfig:
    d:int=16
    k:int=4
    decay:float=.1
    backend:str='dense_reference'
    refresh:int=4
    window:int=4
    W:int=4
    rho:float=.05
    alpha:float=.2
    beta:float=.6
    gamma:float=.2
    low:float=.15
    high:float=.45
    tracking:bool=True
    no_residual:bool=False
    def __post_init__(self):
        if not 0<self.k<=self.d or not 0<self.decay<=1 or min(self.refresh,self.window,self.W)<1:raise ValueError('Invalid tracker dimensions/schedule')
        if self.backend not in ('dense_reference','online_lowrank'):raise ValueError('Unknown backend')

class Tracker:
    def __init__(self,c):
        self.c=c;self.mean=torch.zeros(c.d,dtype=torch.float64)
        self.cov=torch.zeros(c.d,c.d,dtype=torch.float64) if c.backend=='dense_reference' else None
        self.U=torch.eye(c.d,dtype=torch.float64)[:,:c.k];self.values=torch.zeros(c.k,dtype=torch.float64)
        self.factor=torch.zeros(c.d,c.k,dtype=torch.float64) if self.cov is None else None
        self.trace=0.;self.n=0;self.windows=[];self.pending=[];self.history=[];self.previous=None
        self.previous_values=None;self.info={};self.times={'covariance_s':0.,'decomposition_s':0.,'online_factorization_s':0.}
        self.scores={'S':torch.full((c.k,),float('nan'),dtype=torch.float64)}
        self.partition=Partition(self.U,self.scores['S'],c.low,c.high,no_residual=c.no_residual)
    def update(self,z):
        x=torch.as_tensor(z,dtype=torch.float64).detach()
        if x.shape!=(self.c.d,) or not torch.isfinite(x).all():raise ValueError('Invalid tracker input')
        if not self.c.tracking and self.n:return self.partition
        started=time.perf_counter();factor_s=0.;l=self.c.decay
        # Explicit post-update EMA centering convention for Eq.4.
        self.mean=(1-l)*self.mean+l*x;x=x-self.mean
        self.trace=(1-l)*self.trace+l*float(x@x)
        if self.cov is not None:
            self.cov=(1-l)*self.cov+l*torch.outer(x,x);self.cov=(self.cov+self.cov.T)/2
        else:
            # Rank-k truncated incremental covariance factor, independently named approximation.
            B=torch.cat(((1-l)**.5*self.factor,l**.5*x[:,None]),dim=1)
            factor_started=time.perf_counter()
            q,r=torch.linalg.qr(B,mode='reduced');small,s,_=torch.linalg.svd(r,full_matrices=False)
            self.U=(q@small)[:,:self.c.k];self.values=s[:self.c.k].square()
            self.factor=self.U*s[:self.c.k]
            factor_s=time.perf_counter()-factor_started
            self.times['online_factorization_s']+=factor_s
        self.times['covariance_s']+=time.perf_counter()-started-factor_s
        self.n+=1;self.pending.append(x.clone())
        if self.n%self.c.window==0:
            self.windows.append(self.pending);self.pending=[];self.windows=self.windows[-self.c.W:]
        if self.n%self.c.refresh==0 or self.n%self.c.window==0:
            started=time.perf_counter()
            if self.cov is not None:
                v,u=torch.linalg.eigh(self.cov);self.values=v.flip(0)[:self.c.k];self.U=u.flip(1)[:,:self.c.k]
            self.U,self.values,self.info=match(self.previous,self.U,self.values,self.previous_values)
            self.previous=self.U.clone();self.previous_values=self.values.clone()
            if self.n%self.c.window==0:
                self.history.append((self.U.clone(),self.info['reliable']));self.history=self.history[-self.c.W:]
            self.scores=window_persistence_v1(self.U,self.values,self.trace,self.windows,self.history,W=self.c.W,rho=self.c.rho,alpha=self.c.alpha,beta=self.c.beta,gamma=self.c.gamma)
            self.partition=Partition(self.U,self.scores['S'],self.c.low,self.c.high,no_residual=self.c.no_residual)
            self.times['decomposition_s']+=time.perf_counter()-started
        return self.partition
