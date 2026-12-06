"""Incremental original-builder storage with versioned evidence removal.

This is a disclosed reconstruction adapter, not recovered submission code.
No full-user DETACH DELETE or full-scope LLM replay is used.
"""
import json,hashlib,time,logging
from pathlib import Path
from types import SimpleNamespace
from elasticsearch import Elasticsearch,NotFoundError
from neo4j import GraphDatabase
from redis import Redis
from filelock import FileLock
from .consistency import ConsistentStore
from .operations import Memory
from .native_storage import DriverGraph
from .paid_api import LLM
from .l0_document import build_l0_document

class SummaryScheduleGraph:
    """Retain graph evidence; exclude self-dependency from summary scheduling.

    Original semantic merging can create a category->itself relationship.
    It is preserved for audit/retrieval but cannot be a child prerequisite for
    computing that same node's summary or supply its own child evidence.
    """
    def __init__(self,base):self.base=base
    def query(self,query,params=None):
        if 'dirty_children_count' in query:query=query.replace('WHERE NOT child:','WHERE child <> n AND NOT child:')
        if 'AS child_details' in query:query=query.replace('WHERE child.user_id','WHERE child <> n AND child.user_id')
        return self.base.query(query,params=params)

class LiveStore(ConsistentStore):
    kind='live_original_RGMem_incremental_reconstruction'
    def __init__(self,folder,namespace,api,encoder,*,text_only=False,graph_only=False):
        self.namespace=namespace;self.api=api;self.encoder=encoder;self.index='steer_rebuttal_run01'
        c=json.loads(Path(__import__('os').environ['STEER_STORAGE_CONFIG']).read_text())
        self.es=Elasticsearch('http://127.0.0.1:19200',basic_auth=(c['es_user'],c['es_password']),request_timeout=60,max_retries=0)
        self.driver=GraphDatabase.driver('bolt://127.0.0.1:17687',auth=(c['neo_user'],c['neo_password']),notifications_min_severity='OFF')
        self.graph_client=DriverGraph(self.driver);self.redis=Redis(host='127.0.0.1',port=16379,password=c['redis_password'],decode_responses=True)
        self.redis.ping();self.driver.verify_connectivity()
        super().__init__(folder,text_only=text_only,graph_only=graph_only);self.lock=FileLock(str(self.folder/'writer.lock'))
        with self.connect('text') as db:
            db.execute('CREATE TABLE IF NOT EXISTS applied (tx TEXT PRIMARY KEY,version INTEGER,details TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS graph_phase (tx TEXT PRIMARY KEY,payload_sha TEXT,details TEXT)')
        if not self.es.indices.exists(index=self.index):self.es.indices.create(index=self.index,mappings={'properties':{
            'metadata':{'properties':{'user_id':{'type':'keyword'},'role_id':{'type':'integer'},'created_at':{'type':'date'}}},
            'atomic_units':{'type':'nested','properties':{'unit_id':{'type':'keyword'},'unit_type':{'type':'keyword'},'content':{'type':'text'},
                'content_vector':{'type':'dense_vector','dims':3072,'index':True,'similarity':'cosine'}}}}})
        self.memory_graph=None
        if not text_only:
            # Inject real budgeted providers; every algorithmic method is the
            # unchanged released class, including entity linking/inference.
            from l1_memory.graphs.neo4j import MemoryGraph
            from l1_memory.graphs.inference import InferenceProcessor
            from l1_memory.graphs.summary import SummaryProcessor
            from l1_memory.graphs.value_conclusions import ValueConclusionProcessor
            from l1_memory.graphs.graph_retrieval import GraphRetriever
            from config import settings
            mg=MemoryGraph.__new__(MemoryGraph);mg.graph=self.graph_client;mg.embedding_model=encoder;mg.node_label='';mg.llm=LLM(api,'graph_construction')
            mg.config=SimpleNamespace(graph_store=SimpleNamespace(config=SimpleNamespace(base_label=False),custom_prompt=None));mg.llm_provider='budgeted_deepseek'
            mg.threshold=.7;mg.node_similar_threshold=.75;mg.inference_threshold=3;mg.summary_threshold=6
            mg.inference_processor=InferenceProcessor(mg.graph,LLM(api,'graph_inference'));mg.summary_processor=SummaryProcessor(SummaryScheduleGraph(mg.graph),LLM(api,'graph_summary'))
            mg.value_conclusion_processor=ValueConclusionProcessor(mg.llm)
            mg.retriever=GraphRetriever(mg.graph,mg.llm,encoder,mg.config);self.memory_graph=mg
    def execute(self,plan):
        if not plan.incoming.user_id.startswith(self.namespace+':'):raise ValueError('Foreign experiment scope')
        with self.lock:return super().execute(plan)
    def remove_evidence(self,user,id,tx):
        rows=self.graph_client.query('''MATCH (a {user_id:$user})-[r:RELATED_TO]->(b {user_id:$user})
            RETURN elementId(a) AS source,elementId(b) AS target,elementId(r) AS edge,properties(r) AS properties''',{'user':user})
        for row in rows:
            props=row['properties'];history=props.get('history',[]);conclusions=props.get('l1_conclusions',[])
            h=[x for x in history if json.loads(x).get('memory_id')!=id]
            c=[x for x in conclusions if json.loads(x).get('source_memory_id')!=id]
            if h==history and c==conclusions:continue
            self.graph_client.query('''MERGE (v:SteerGraphEvidenceVersion {tx:$tx,edge_id:$edge})
                ON CREATE SET v.user_id=$user,v.before_payload=$payload''',{'tx':tx,'edge':row['edge'],'user':user,'payload':json.dumps(props)})
            if h:
                self.graph_client.query('''MATCH ()-[r]->() WHERE elementId(r)=$edge SET r.history=$history,r.l1_conclusions=$conclusions,
                    r.inference=null,r.last_inference_update=null,r.mentions=0''',{'edge':row['edge'],'history':h,'conclusions':c})
            else:self.graph_client.query('MATCH ()-[r]->() WHERE elementId(r)=$edge DELETE r',{'edge':row['edge']})
            # Invalidate dependent summaries up the actual classification graph.
            self.graph_client.query('''MATCH (n) WHERE elementId(n)=$source
                OPTIONAL MATCH (p:abstract {user_id:$user})-[:RELATED_TO*0..10]->(n)
                WITH n,collect(DISTINCT p) AS parents WITH parents+[n] AS affected UNWIND affected AS a
                SET a.summary=null,a.last_summary_update=null,a.is_dirty=true''',{'source':row['source'],'user':user})
        # Preserve orphan node properties for audit but exclude them from
        # unchanged GraphRetriever, which uses :event/:abstract labels.
        self.graph_client.query('''MATCH (n {user_id:$user}) WHERE (n:event OR n:abstract) AND NOT (n)-[:RELATED_TO]-()
            SET n:SteerArchived REMOVE n:event:abstract SET n.is_dirty=false,n.summary=null''',{'user':user})
    def flush(self,user,timestamp):
        if self.text_only:return
        mg=self.memory_graph;errors=self.api.errors
        leaves=self.graph_client.query('''MATCH (n:abstract {user_id:$user,is_dirty:true})
            WHERE (n)-[:RELATED_TO]->(:event) RETURN elementId(n) AS id''',{'user':user})
        for row in leaves:
            mg.summary_processor.update_community_summary(row['id'],timestamp)
            self.graph_client.query('MATCH (n) WHERE elementId(n)=$id AND n.summary IS NOT NULL SET n.is_dirty=false',{'id':row['id']})
        # A node with no current evidence has no valid summary to generate.
        self.graph_client.query('''MATCH (n:abstract {user_id:$user,is_dirty:true}) WHERE NOT (n)-[:RELATED_TO]->()
            SET n.summary=null,n.is_dirty=false,n.steer_empty_evidence=true''',{'user':user})
        mg.summary_processor.summarize_dirty_nodes(user,1,timestamp)
        if self.api.errors!=errors:raise RuntimeError('Original graph processor caught a provider error; do not commit')
        pending=self.graph_client.query('MATCH (n:abstract {user_id:$user,is_dirty:true}) RETURN count(n) AS n',{'user':user})[0]['n']
        if pending:
            from .graph_cycles import resolve_sink_cycles
            for _ in range(pending):
                if not resolve_sink_cycles(self.graph_client,mg.summary_processor.llm,user,1,timestamp,self.folder/'cyclic_summary_recovery.jsonl'):break
                mg.summary_processor.summarize_dirty_nodes(user,1,timestamp)
                if self.api.errors!=errors:raise RuntimeError('Graph cycle summary provider error; do not commit')
                pending=self.graph_client.query('MATCH (n:abstract {user_id:$user,is_dirty:true}) RETURN count(n) AS n',{'user':user})[0]['n']
                if not pending:break
        if pending:raise RuntimeError(f'Graph dirty barrier incomplete: {pending}')
    def recover(self,user):
        if not user.startswith(self.namespace+':'):raise ValueError('Foreign scope')
        with self.lock:
            with self.connect('text') as db:pending=db.execute("SELECT tx,id,payload FROM outbox WHERE user=? AND status!='committed' ORDER BY rowid",(user,)).fetchall()
            if not pending:return
            self.redis.set('steer:pending:'+user,'1')
            for tx,id,payload in pending:
                with self.connect('text') as db:applied=db.execute('SELECT 1 FROM applied WHERE tx=?',(tx,)).fetchone()
                if applied or payload is None:continue
                m=Memory(**json.loads(payload));docid=hashlib.sha256((user+'\0'+id).encode()).hexdigest();errors=self.api.errors
                if not self.graph_only:
                    if m.tombstone:
                        try:self.es.delete(index=self.index,id=docid,refresh=True)
                        except NotFoundError:pass
                    else:self.es.index(index=self.index,id=docid,document=build_l0_document(m,self.encoder),refresh=True)
                details={}
                if not self.text_only:
                    payload_sha=hashlib.sha256(payload.encode()).hexdigest()
                    with self.connect('text') as db:phase=db.execute('SELECT payload_sha,details FROM graph_phase WHERE tx=?',(tx,)).fetchone()
                    if phase:
                        if phase[0]!=payload_sha:raise RuntimeError('Graph phase belongs to a different payload')
                        details=json.loads(phase[1])
                    else:
                        self.remove_evidence(user,id,tx)
                        if not m.tombstone:
                            details=self.memory_graph.add({'memory_id':id,'core_fact':m.text,'conclusions':(m.source_document or {}).get('conclusions',[]), 'created_at':m.valid_time},{'user_id':user,'role_id':1})
                        if self.api.errors!=errors:raise RuntimeError('Caught original graph LLM failure; outbox remains pending')
                        # Retrying a later summary barrier must not replay a
                        # successful native graph write or increment counters.
                        with self.connect('text') as db:db.execute('INSERT INTO graph_phase VALUES(?,?,?)',(tx,payload_sha,json.dumps(details)))
                    self.flush(user,m.observed_time)
                    self.graph_client.query('''MERGE (v:SteerMemoryVersion {user_id:$user,memory_id:$id,version:$version})
                        ON CREATE SET v.payload=$payload,v.tx=$tx,v.tombstone=$deleted,v.slot=$slot''',
                        {'user':user,'id':id,'version':m.version,'payload':payload,'tx':tx,'deleted':m.tombstone,'slot':m.slot})
                with self.connect('text') as db:db.execute('INSERT INTO applied VALUES(?,?,?)',(tx,m.version,json.dumps(details)))
            super().recover(user);self.redis.delete('steer:pending:'+user)
    def barrier(self,user):
        if self.pending(user) or self.redis.get('steer:pending:'+user):raise RuntimeError('Memory outbox barrier incomplete')
        if not self.text_only:
            n=self.graph_client.query('MATCH (n:abstract {user_id:$user,is_dirty:true}) RETURN count(n) AS n',{'user':user})[0]['n']
            if n:raise RuntimeError('Dirty graph')
    def audit(self,user):
        result=super().audit(user);self.barrier(user);return result
    def close(self):self.es.close();self.driver.close();self.redis.close()

def live_retriever(store,trace_callback=None):
    import ast,typing,asyncio
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.documents import Document
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from l0_memory.embedding_interface.base import EmbeddingBase
    from config import settings
    from .rgmem_adapter import load_original_l2
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[1]
    # Only the dedicated run index changes; numerical retrieval settings are
    # frozen to the released config and shared across every condition.
    cfg=SimpleNamespace(**{k:getattr(settings,k) for k in dir(settings) if k.isupper()});cfg.ES_INDEX_TOPICAL_L0=store.index
    from .retrieval_guard import StrictRetriever,ObservedES,ObservedGraph,stable_graph_result
    search_es=ObservedES(store.es)
    wrapper=SimpleNamespace(es=search_es)
    env=dict(List=typing.List,Dict=typing.Dict,Any=typing.Any,Optional=typing.Optional,settings=cfg,BaseRetriever=BaseRetriever,
        CallbackManagerForRetrieverRun=CallbackManagerForRetrieverRun,Document=Document,ElasticsearchClient=object,EmbeddingBase=object,
        logger=logging.getLogger('live_retriever'),time=time)
    source=root/'l0_memory/rag_system/elasticsearch_retriever.py';cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ElasticsearchRetriever')
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),env)
    retriever=env['ElasticsearchRetriever'](es_client=wrapper,embedding_client=store.encoder,llm_client=LLM(store.api,'retrieval_keywords'),top_k=30)
    class L0:
        def retrieve_recency(self,user,role):
            store.barrier(user)
            if store.graph_only:return []
            hits=search_es.search(index=store.index,size=5,query={'bool':{'filter':[{'term':{'metadata.user_id':user}},{'term':{'metadata.role_id':role}}]}},sort=[{'metadata.created_at':'desc'}])['hits']['hits']
            return [{**h['_source']['atomic_units'][0],'parent_created_at':h['_source']['metadata']['created_at']} for h in hits]
        def retrieve_relevance(self,user,role,query,keywords):
            store.barrier(user)
            if store.graph_only:return {'core_facts':[],'conclusions':[]}
            result=retriever._get_relevant_documents(query,run_manager=None,user_id=user,role_id=role,keywords=keywords)
            return {k:[d.metadata for d in result.get(k,[])] for k in ('core_facts','conclusions')}
    class L1:
        def retrieve(self,user,role,queries):
            store.barrier(user)
            if store.text_only:return {}
            graph_retriever=store.memory_graph.retriever
            observed=type(graph_retriever).__new__(type(graph_retriever));observed.__dict__.update(graph_retriever.__dict__)
            observed.graph=ObservedGraph(graph_retriever.graph)
            result=observed.extract_knowledge(queries,{'user_id':user,'role_id':role})
            if result.get('error'):raise RuntimeError(result['error'])
            return stable_graph_result(result)
    return StrictRetriever(load_original_l2(L0(),L1()),trace_callback)
