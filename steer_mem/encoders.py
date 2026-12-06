import hashlib,json,re
import torch
from torch import nn

class FixedEncoder:
    """Immutable explicit encoder contract. No API failure fallback."""
    def __init__(self,encode,*,provider,model,revision,dimension,normalize=False):
        self._encode=encode
        self.spec=dict(provider=provider,model=model,revision=revision,dimension=dimension,normalize=normalize)
        self.identity=hashlib.sha256(json.dumps(self.spec,sort_keys=True).encode()).hexdigest()
    def __call__(self,text):
        x=torch.as_tensor(self._encode(text),dtype=torch.float64).detach().clone()
        if x.shape!=(self.spec['dimension'],) or not torch.isfinite(x).all() or x.norm()==0:
            raise ValueError('Invalid embedding; no fallback')
        if self.spec['normalize']: x=x/x.norm()
        return x

def mock_encoder(d):
    """Deterministic lexical hashing ONLY for labelled synthetic tests, not semantic benchmark."""
    def encode(text):
        x=torch.zeros(d,dtype=torch.float64)
        for token in re.findall(r'\w+',text.lower()):
            digest=hashlib.sha256(token.encode()).digest()
            x[int.from_bytes(digest[:4],'big')%d]+=1 if digest[4]%2 else -1
        return x
    return FixedEncoder(encode,provider='offline_synthetic',model='lexical_hash',revision='v1',dimension=d,normalize=True)

class Representation(nn.Module):
    """Derived local low-rank residual adapter. Q bridges orth loss into z."""
    def __init__(self,d,k,learned=True):
        super().__init__();self.learned=learned
        self.Q=nn.Parameter(torch.randn(d,k,dtype=torch.float64)*0.2)
        self.R=nn.Parameter(torch.randn(k,d,dtype=torch.float64)*0.03)
        self.decoder=nn.Linear(d,d,bias=False,dtype=torch.float64)
        with torch.no_grad(): self.decoder.weight.copy_(torch.eye(d,dtype=torch.float64))
        self.classifier=nn.Linear(d,3,dtype=torch.float64)
        self.text_head=nn.Linear(d,4,dtype=torch.float64)
        if not learned:
            for p in self.parameters():p.requires_grad_(False)
    def forward(self,e):
        return e+(e@self.R.T)@self.Q.T if self.learned else e
