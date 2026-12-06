"""Offline contract adapters and original, unmodified L2 method execution.

The offline adapters do NOT claim to implement original ES ranking/LLM graph
construction. They expose typed evidence records for state-transition tests.
"""
import ast,asyncio,logging,typing
from pathlib import Path
import torch

def load_original_l2(l0,l1):
    root=Path(__file__).resolve().parents[1]
    env=dict(asyncio=asyncio,logger=logging.getLogger('offline_l2'),L2_RETRIEVAL_TIMEOUT=120.,L0Adapter=lambda:l0,L1Adapter=object)
    env.update({k:getattr(typing,k) for k in ('List','Dict','Tuple','Optional')})
    formatter=root/'l2_retrieval/formatter.py';exec(compile(formatter.read_text(encoding='utf-8'),str(formatter),'exec'),env)
    source=root/'l2_retrieval/retriever.py';tree=ast.parse(source.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='L2Retriever')
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),env)
    return env['L2Retriever'](l1)

class OfflineAdapters:
    def __init__(self,store,encoder,trace,text_only=False,graph_only=False):
        self.store=store;self.encoder=encoder;self.trace=trace;self.text_only=text_only;self.graph_only=graph_only
    def rank(self,user,query,layer):
        q=self.encoder(query);rows=self.store.rows(user,layer)
        def score(r):
            similarity=float(torch.nn.functional.cosine_similarity(q,torch.tensor(r.embedding,dtype=q.dtype),dim=0))
            return similarity+(.05 if r.slot=='personalized' else 0.)
        return sorted(rows,key=lambda r:(score(r),r.valid_time,r.memory_id),reverse=True)[:5]
    def retrieve_recency(self,user,role):
        self.trace.append('rgmem_l0_recency')
        return [] if self.graph_only else [{'content':r.text,'parent_created_at':r.valid_time} for r in self.store.rows(user)[-5:]]
    def retrieve_relevance(self,user,role,query,keywords):
        self.trace.append('rgmem_l0_relevance')
        return {'core_facts':[] if self.graph_only else [{'content':r.text,'parent_created_at':r.valid_time} for r in self.rank(user,query,'text')],'conclusions':[]}
    def retrieve(self,user,role,queries):
        self.trace.append('rgmem_l1_relevance')
        if self.text_only:return {}
        out={}
        for q in queries:
            for r in self.rank(user,q['name'],'graph'):
                out.setdefault(r.entity,{'summaries':[],'inferences':[],'one_hop_details':[]})['one_hop_details'].append({'source':r.entity,'target':r.value,'relationship_type':r.relation,'history':[{'timestamp':r.valid_time,'relationship_content':r.text}]})
        return out

class OriginalServices:
    """Explicit real-service facade; never silently substitutes offline stores."""
    def __init__(self,l0_extractor,memory_graph,l2_retriever):
        self.extractor=l0_extractor;self.graph=memory_graph;self.retriever=l2_retriever
    def add_rgmem(self,memory,scope):return self.graph.add(memory,scope)
    async def retrieve(self,**kwargs):return await self.retriever.retrieve(**kwargs)
