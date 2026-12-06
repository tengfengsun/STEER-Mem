import asyncio,torch
from datetime import datetime
from .tracker import Tracker,TrackerConfig
from .encoders import Representation
from .trainer import Trainer
from .policy import Policy,ACTIONS
from .pseudo_labels import evidence_plans
from .rgmem_adapter import OfflineAdapters,load_original_l2

class Engine:
    def __init__(self,encoder,store,*,seed=17,config=None,learned_adapter=True,rule_only=False,no_projection=False,frozen_after=None,text_only=False,graph_only=False,weights=None,projected_input=True,graph_signal=True,retriever=None,disabled_actions=()):
        torch.manual_seed(seed);self.encoder=encoder;self.store=store;self.trace=[];self.records=[]
        self.config=config or TrackerConfig(d=encoder.spec['dimension'],k=min(4,encoder.spec['dimension']))
        self.tracker=Tracker(self.config);self.model=Representation(self.config.d,self.config.k,learned_adapter)
        self.trainer=Trainer(self.model,self.config,weights);self.policy=Policy(self.config.d,projected_input=projected_input)
        self.optimizer=torch.optim.AdamW(self.policy.parameters(),lr=.02,weight_decay=.01)
        self.rule_only=rule_only;self.no_projection=no_projection;self.frozen_after=frozen_after;self.n=0
        self.graph_signal=graph_signal
        self.service_kind=store.kind;self.failed=False
        self.scope=None;self.last_observed=None
        self.disabled_actions=tuple(disabled_actions);self.projection_audit=None
        if text_only and graph_only:raise ValueError('Mutually exclusive ablations')
        if (text_only,graph_only)!=(store.text_only,store.graph_only):raise ValueError('Storage/engine ablation mismatch')
        if retriever is None:
            if store.kind!='offline_sqlite_contract':raise ValueError('Real storage requires explicit original RGMem retriever injection')
            self.adapters=OfflineAdapters(store,encoder,self.trace,text_only,graph_only)
            self.retriever=load_original_l2(self.adapters,self.adapters)
        else:self.retriever=retriever
    def ingest(self,memory):
        try:return self._ingest(memory)
        except Exception:
            self.failed=True
            raise
    def _ingest(self,memory):
        if self.failed:raise RuntimeError('Prior failed step requires state reconciliation; cannot continue')
        if self.scope is not None and self.scope!=memory.user_id:raise ValueError('One personalized tracker per user; cross-user stream refused')
        observed=datetime.fromisoformat(memory.observed_time)
        if self.last_observed is not None and observed<datetime.fromisoformat(self.last_observed):raise ValueError('Observed stream must be chronological')
        if self.frozen_after is not None and self.n>=self.frozen_after:
            self.trace.append('frozen_skip');return {'frozen':True}
        e=self.encoder(memory.text)
        if not torch.allclose(e,torch.tensor(memory.embedding,dtype=e.dtype)):raise ValueError('Immutable embedding mismatch')
        old_partition=self.tracker.partition
        with torch.no_grad():z=self.model(e)
        # Lagged, sample-level target from previous partition only.
        ps=float(old_partition.protected(z).square().sum());pc=float(old_partition.contextual(z).square().sum())
        energies=[ps,pc,max(0.,float(z.square().sum())-ps-pc)]
        label=max(range(3),key=lambda i:energies[i]) if max(energies)>0 else 2
        part=self.tracker.update(z);self.trace.append('tracker')
        finite=self.tracker.scores['S'][torch.isfinite(self.tracker.scores['S'])]
        stability=float(finite.mean()) if len(finite) else 0.
        teacher,plans,aux=evidence_plans(memory,self.store.rows(memory.user_id,include_tombstone=True),part,z,graph_signal=self.graph_signal,summary_ids=memory.evidence_ids if memory.slot=='summary' else (),stability=stability,summary_encoder=self.encoder)
        if self.disabled_actions:
            from .operations import Plan
            plans={a:p for a,p in plans.items() if a not in self.disabled_actions}
            if teacher not in plans:
                plans['Keep']=Plan(memory.memory_id+':Keep','Keep','DISCARD',memory,mode='incoming_only',reason='disabled-action ablation preserves prior state')
                teacher='Keep'
        features=self.policy.features(z.detach(),part,aux)
        training=[]
        if not self.rule_only:
            training.append(self.policy.learn(features,ACTIONS.index(teacher),part.stable,self.optimizer,not self.no_projection,audit=self.projection_audit))
            selected,logits=self.policy.choose(features,list(plans))
        else:selected=teacher;logits=None
        self.trace.append('policy');plan=plans[selected]
        try:
            result=self.store.execute(plan);self.store.audit(memory.user_id)
        except Exception:
            self.failed=True
            raise
        self.trace.append('operation_adapter')
        # Only committed graph records can provide alignment targets. Keep has no target.
        graph=self.store.get(memory.user_id,plan.target_id or plan.incoming.memory_id,'graph')
        g=None
        align_text=e
        if graph is not None and not graph.tombstone:
            serial=f'{graph.entity} {graph.relation} {graph.value}'
            g=self.encoder(serial)
            align_text=self.encoder(graph.text)
        # Every observed input participates in tracking/direction learning, even
        # when no graph pair exists. Missing alignment evidence is explicitly undefined.
        self.trainer.observe(e,(memory.entity,memory.relation,memory.value),g,label,('INSERT','MERGE','UPDATE','DISCARD').index(plan.primitive),align_text=align_text)
        self.tracker,refresh=self.trainer.train_refresh();self.trace.append('representation_refresh')
        self.n+=1
        self.scope=memory.user_id;self.last_observed=memory.observed_time
        row={'id':memory.memory_id,'teacher':teacher,'selected':selected,'logits':logits,'allowed':list(plans),'reason':plan.reason,'aux_features':aux,'stability_known':bool(len(finite)),'training':training,'refresh':refresh,'store':result,'source_kind':self.service_kind}
        self.records.append(row);return row
    def query(self,query,user):
        if self.failed:raise RuntimeError('Failed engine cannot serve evaluation')
        if self.scope is not None and self.scope!=user:raise ValueError('Query cannot cross personalized tracker scope')
        # Native L2 catches worker exceptions and can emit partial context.
        # Validate once outside that exception boundary before any QA context.
        if self.store.pending(user):raise RuntimeError('Pending memory update blocks QA retrieval')
        barrier=getattr(self.store,'barrier',None)
        if barrier is not None:barrier(user)
        self.trace.append('original_rgmem_l2')
        return asyncio.run(self.retriever.retrieve(query=query,user_id=user,role_id=1,entity_queries=[{'name':query,'retrieve':['history','conclusions','summary','inference']}],retrieval_type='hybrid'))
