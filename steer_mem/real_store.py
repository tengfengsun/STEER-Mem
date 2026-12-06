"""Derived full-scope rebuild adapter using ORIGINAL MemoryGraph.add.

Not an original online RGMem execution schedule. Rebuild can incur repeated LLM
calls; cross-service failure remains pending until reconciliation completes.
This code is NOT a report that real ES/Neo4j acceptance passed.
"""
import json
from copy import deepcopy
from filelock import FileLock
from .consistency import ConsistentStore
from .operations import Memory
from .ledger import real_guard

class RealRGMemStore(ConsistentStore):
    kind='real_rgmem_rebuild_derived'
    def __init__(self,folder,*,es,memory_graph,index,namespace,role_id=1,execute_real=False):
        # Phase 6 audit: DETACH DELETE below destroys graph-side evidence and
        # LLM replay may change entity resolution. A paid flag cannot waive it.
        raise RuntimeError('Full-scope rebuild disabled: historical graph evidence and RGMem graph semantics preservation are unverified; implement and accept incremental original-builder reconciliation first')
        real_guard(execute_real)
        if not namespace.startswith('steer_reconstruction_') or not index.startswith(namespace):raise ValueError('Dedicated reconstruction namespace required')
        if not role_id:raise ValueError('Explicit role scope required')
        self.es=es;self.memory_graph=memory_graph;self.index=index;self.namespace=namespace;self.role_id=role_id
        super().__init__(folder)
    def execute(self,plan):
        if not plan.incoming.user_id.startswith(self.namespace+':'):raise ValueError('Foreign user outside dedicated namespace')
        source=plan.incoming.source_document
        if plan.action not in ('Keep','Delete','Promote','Demote') and not source:raise ValueError('Original L0 extraction payload required; no fabricated extraction')
        with FileLock(str(self.folder/'writer.lock')):
            return super().execute(plan)
    def document(self,m):
        doc=deepcopy(m.source_document)
        if not doc or 'metadata' not in doc:raise ValueError('Missing original L0 payload')
        # Reconstructed semantic operation changes the canonical core fact; metadata is versioned.
        doc.update(memory_id=m.memory_id,core_fact=m.text)
        doc['metadata'].update(user_id=m.user_id,role_id=self.role_id,created_at=m.valid_time)
        units=[u for u in doc.get('atomic_units',[]) if u['unit_type']!='core_fact']
        units.insert(0,{'unit_id':m.memory_id+'_core','unit_type':'core_fact','content':m.text,'content_vector':m.embedding})
        doc['atomic_units']=units
        doc['reconstruction_provenance']={'version':m.version,'evidence_ids':m.evidence_ids,'slot':m.slot,'valid_time':m.valid_time,'observed_time':m.observed_time}
        return doc
    def recover(self,user):
        if not user.startswith(self.namespace+':'):raise ValueError('Foreign scope')
        with self.connect('text') as db:
            pending=db.execute("SELECT tx,id,payload FROM outbox WHERE user=? AND status!='committed' ORDER BY rowid",(user,)).fetchall()
            records=[Memory(**json.loads(row[0])) for row in db.execute('SELECT payload FROM records WHERE user=? ORDER BY id',(user,))]
        if not pending:return
        # All documents are scoped; no unfiltered index delete is issued.
        for m in records:
            if m.tombstone:
                try:self.es.delete(index=self.index,id=m.memory_id,refresh='wait_for')
                except Exception as exc:
                    if getattr(exc,'status_code',None)!=404:raise
            else:self.es.index(index=self.index,id=m.memory_id,document=self.document(m),refresh='wait_for')
        scope={'user_id':user,'role_id':self.role_id}
        self.memory_graph.graph.query('MATCH (n {user_id:$user_id,role_id:$role_id}) DETACH DELETE n',params=scope)
        for m in sorted((r for r in records if not r.tombstone),key=lambda r:(r.valid_time,r.memory_id)):
            doc=self.document(m)
            result=self.memory_graph.add({'memory_id':m.memory_id,'core_fact':m.text,'conclusions':doc.get('conclusions',[]),'created_at':m.valid_time},scope)
            written=result.get('write_results',{}).get('added_entities',[])
            verified=[row for batch in written for row in (batch if isinstance(batch,list) else [batch]) if isinstance(row,dict) and row.get('source_id') and row.get('rel_id')]
            if not verified:raise RuntimeError('Original graph builder produced no verified write')
        if records:
            self.memory_graph.summary_processor.summarize_dirty_nodes(user_id=user,role_id=self.role_id,trigger_timestamp=max(r.valid_time for r in records))
        remaining=self.memory_graph.graph.query('MATCH (n:abstract {user_id:$user_id,role_id:$role_id,is_dirty:true}) RETURN count(n) AS remaining',params=scope)
        if remaining and remaining[0]['remaining']:raise RuntimeError('Dirty graph remains; keep outbox pending')
        self.apply_state_semantics(records,scope)
        # Commit offline mirror/outbox only after both external projections complete.
        super().recover(user)

    def apply_state_semantics(self,records,scope):
        """Derived graph execution after the unchanged upstream graph builder.

        Personalized event targets also become abstract summary nodes, a type the
        original GraphRetriever already consumes. A later demotion rebuilds the
        unpromoted graph from canonical evidence, removing these derived labels.
        Summary operations create a separately identifiable abstract summary node.
        Neither extraction nor the native L2/Cypher retrieval algorithm is patched.
        """
        for memory in records:
            if memory.tombstone:continue
            params={**scope,'memory_id':memory.memory_id,'text':memory.text,
                'timestamp':memory.valid_time,'evidence_ids':list(memory.evidence_ids),
                'embedding':memory.embedding,'version':memory.version}
            if memory.slot=='personalized':
                result=self.memory_graph.graph.query('''
                    MATCH (source {user_id:$user_id,role_id:$role_id})-[rel:RELATED_TO]->(target {user_id:$user_id,role_id:$role_id})
                    WHERE any(entry IN coalesce(rel.history,[]) WHERE apoc.convert.fromJsonMap(entry).memory_id=$memory_id)
                    SET target:abstract:SteerPersonalized, target.summary=$text,
                        target.last_summary_update=$timestamp, target.steer_slot='personalized',
                        target.steer_evidence_ids=$evidence_ids, target.steer_version=$version,
                        target.steer_profile_memory=$memory_id
                    RETURN count(DISTINCT target) AS changed
                ''',params=params)
                if not result or not result[0]['changed']:raise RuntimeError('Promotion has no source-evidenced graph target')
            elif memory.slot=='summary':
                self.memory_graph.graph.query('''
                    MERGE (summary:abstract:SteerSummary {user_id:$user_id,role_id:$role_id,name:$memory_id})
                    SET summary.embedding=$embedding,summary.summary=$text,
                        summary.last_summary_update=$timestamp,summary.type='abstract',
                        summary.steer_slot='summary',summary.steer_evidence_ids=$evidence_ids,
                        summary.steer_version=$version,summary.is_dirty=false
                ''',params=params)

    def readiness(self):
        return {'real_database_acceptance':'PENDING','schedule':'full_scope_rebuild_derived',
            'original_graph_builder':'MemoryGraph.add unchanged',
            'promotion_authority_in_original_graph_retrieval':'derived abstract-summary execution implemented; native database acceptance PENDING',
            'formal_benchmark_allowed':False}
