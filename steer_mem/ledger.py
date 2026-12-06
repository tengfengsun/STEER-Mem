import json,time,hashlib,os
from pathlib import Path

class Ledger:
    def __init__(self,path):self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
    def append(self,kind,**fields):
        if any('key' in k.lower() or 'password' in k.lower() for k in fields):raise ValueError('Credentials forbidden in logs')
        row={'kind':kind,'time_ns':time.time_ns(),**fields}
        with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    def api(self,*,provider,model,version,stage,usage,rate_source,actual_cost=None,status='ok'):
        self.append('api',provider=provider,model=model,version=version,stage=stage,usage=usage,rate_source=rate_source,actual_cost=actual_cost,status=status,cost_known=actual_cost is not None)

def real_guard(explicit=False):
    if not explicit or os.getenv('ENABLE_PAID_EXPERIMENTS')!='true':raise RuntimeError('Real execution requires explicit user switch and paid environment gate')
