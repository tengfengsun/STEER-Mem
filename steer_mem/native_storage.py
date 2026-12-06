"""Real local storage acceptance for typed fixtures, NOT LLM extraction acceptance.

Actual ES nested-vector storage, Neo4j nodes/relations and Redis barriers are used.
The original retrieval class methods run against these clients. No fake database
or fabricated benchmark score is returned by this channel.
"""
from pathlib import Path
from types import SimpleNamespace
from typing import List,Dict,Any,Optional
import ast,asyncio,hashlib,json,logging,subprocess
from urllib.parse import urlparse
from filelock import FileLock
from .consistency import ConsistentStore
from .operations import Memory

ROOT=Path(__file__).resolve().parents[1]

def local_credentials():
    value=subprocess.check_output(['wsl','-d','Ubuntu','--','cat','/home/stf/.local/share/steer-reconstruction-phase6/private/credentials.json'],stderr=subprocess.DEVNULL)
    return json.loads(value.decode('utf-8'))

class DriverGraph:
    def __init__(self,driver):self.driver=driver
    def query(self,query,params=None):
        with self.driver.session(database='neo4j') as session:
            return [r.data() for r in session.run(query,params or {})]

class NativeProjectionStore(ConsistentStore):
    kind='real_local_typed_storage_acceptance'
    def __init__(self,folder,namespace,*,allow_storage_tests=False):
        if not allow_storage_tests or not namespace.startswith('steer_reconstruction_'):raise ValueError('Explicit isolated local storage channel required')
        from elasticsearch import Elasticsearch
        from neo4j import GraphDatabase
        from redis import Redis
        c=local_credentials();self.namespace=namespace;self.index=namespace.lower();self.external_fail_once=False
        self.es=Elasticsearch('http://127.0.0.1:19200',basic_auth=(c['es_user'],c['es_password']),request_timeout=20,max_retries=0)
        self.driver=GraphDatabase.driver('bolt://127.0.0.1:17687',auth=(c['neo_user'],c['neo_password']))
        self.graph_client=DriverGraph(self.driver)
        self.redis=Redis(host='127.0.0.1',port=16379,password=c['redis_password'],decode_responses=True)
        self.redis.ping();self.driver.verify_connectivity();self.es.info()
        self._lock=FileLock(str(Path(folder).with_suffix('.writer.lock')))
        super().__init__(folder)
        if not self.es.indices.exists(index=self.index):
            self.es.indices.create(index=self.index,mappings={'properties':{
                'metadata':{'properties':{'user_id':{'type':'keyword'},'role_id':{'type':'integer'},'created_at':{'type':'date'}}},
                'atomic_units':{'type':'nested','properties':{'unit_id':{'type':'keyword'},'unit_type':{'type':'keyword'},'content':{'type':'text'},
                    'content_vector':{'type':'dense_vector','dims':4,'index':True,'similarity':'cosine'}}}}})
    def execute(self,plan):
        if not plan.incoming.user_id.startswith(self.namespace+':'):raise ValueError('Refuse foreign user namespace')
        with self._lock:return super().execute(plan)
    def recover(self,user):
        if not user.startswith(self.namespace+':'):raise ValueError('Refuse foreign scope')
        with self._lock:
            with self.connect('text') as db:
                pending=db.execute("SELECT tx,id,payload FROM outbox WHERE user=? AND status!='committed' ORDER BY rowid",(user,)).fetchall()
            if not pending:return
            self.redis.set(self.namespace+':barrier:'+user,'pending')
            for tx,id,payload in pending:
                if payload is None:continue
                m=Memory(**json.loads(payload));docid=hashlib.sha256((user+'\0'+id).encode()).hexdigest()
                if m.tombstone:
                    from elasticsearch import NotFoundError
                    try:self.es.delete(index=self.index,id=docid,refresh='wait_for')
                    except NotFoundError:pass
                else:
                    self.es.index(index=self.index,id=docid,document={'memory_id':m.memory_id,'core_fact':m.text,'conclusions':[],
                        'metadata':{'user_id':user,'role_id':1,'created_at':m.valid_time},'version':m.version,'slot':m.slot,
                        'observed_time':m.observed_time,'evidence_ids':list(m.evidence_ids),
                        'atomic_units':[{'unit_id':id+'_core','unit_type':'core_fact','content':m.text,'content_vector':m.embedding}]},refresh='wait_for')
                if self.external_fail_once:
                    self.external_fail_once=False;raise OSError('Injected stop after real ES commit, before real Neo4j write')
                params={'namespace':self.namespace,'user':user,'id':id,'version':m.version,'payload':payload,'entity':m.entity,
                    'value':m.value,'embedding':m.embedding,'text':m.text,'slot':m.slot,'time':m.valid_time,
                    'history':json.dumps({'memory_id':id,'timestamp':m.valid_time,'relationship_content':m.text}),
                    'tx':tx,'deleted':m.tombstone}
                self.graph_client.query('''
                    MERGE (record:SteerRecord {steer_namespace:$namespace,user_id:$user,memory_id:$id})
                    SET record.role_id=1, record.name=$value,record.embedding=$embedding,record.version=$version,
                        record.payload=$payload,record.steer_slot=$slot,record.tombstone=$deleted
                    MERGE (version:SteerVersion {steer_namespace:$namespace,user_id:$user,memory_id:$id,version:$version})
                    ON CREATE SET version.payload=$payload,version.tx_id=$tx
                    MERGE (record)-[:HAS_VERSION]->(version)
                ''',params)
                self.graph_client.query('''MATCH ()-[edge:RELATED_TO]->(record:SteerRecord {steer_namespace:$namespace,user_id:$user,memory_id:$id}) DELETE edge''',params)
                self.graph_client.query('''MATCH (record:SteerRecord {steer_namespace:$namespace,user_id:$user,memory_id:$id}) REMOVE record:event:abstract SET record.summary=null''',params)
                if not m.tombstone:
                    self.graph_client.query('''
                        MERGE (source:abstract {steer_namespace:$namespace,user_id:$user,name:$entity})
                        SET source.role_id=1,source.embedding=$embedding,source.is_dirty=false
                        WITH source MATCH (record:SteerRecord {steer_namespace:$namespace,user_id:$user,memory_id:$id})
                        SET record:event
                        MERGE (source)-[edge:RELATED_TO]->(record)
                        SET edge.type='event',edge.history=[$history],edge.l1_conclusions=[],edge.version=$version
                    ''',params)
                    if m.slot in ('personalized','summary'):
                        self.graph_client.query('''MATCH (record:SteerRecord {steer_namespace:$namespace,user_id:$user,memory_id:$id}) SET record:abstract,record.summary=$text,record.last_summary_update=$time''',params)
            super().recover(user)
            self.redis.delete(self.namespace+':barrier:'+user)
    def barrier(self,user):
        if self.pending(user) or self.redis.get(self.namespace+':barrier:'+user):raise RuntimeError('Memory barrier incomplete')
        dirty=self.graph_client.query('MATCH (n:abstract {steer_namespace:$ns,user_id:$user,is_dirty:true}) RETURN count(n) AS n',{'ns':self.namespace,'user':user})[0]['n']
        if dirty:raise RuntimeError('Dirty graph barrier incomplete')
    def audit(self,user):
        report=super().audit(user);self.barrier(user)
        rows=self.rows(user,include_tombstone=True)
        for m in rows:
            docid=hashlib.sha256((user+'\0'+m.memory_id).encode()).hexdigest()
            exists=bool(self.es.exists(index=self.index,id=docid))
            if exists==m.tombstone:raise RuntimeError('Real ES visibility mismatch')
            if exists:
                doc=self.es.get(index=self.index,id=docid)['_source']
                if (doc['version'],doc['slot'],doc['core_fact'],doc['metadata']['created_at'],doc['observed_time'])!=(m.version,m.slot,m.text,m.valid_time,m.observed_time):raise RuntimeError('Real ES state mismatch')
            found=self.graph_client.query('MATCH (n:SteerRecord {steer_namespace:$ns,user_id:$user,memory_id:$id}) RETURN n.version AS version,n.tombstone AS deleted',{'ns':self.namespace,'user':user,'id':m.memory_id})
            if not found or found[0]!={'version':m.version,'deleted':m.tombstone}:raise RuntimeError('Real graph version mismatch')
        report.update(real_elasticsearch=True,real_neo4j=True,real_redis=True,semantic_extraction='NOT_TESTED_requires_real_model',full_scope_rebuild_used=False)
        return report
    def close(self):self.es.close();self.driver.close();self.redis.close()

def native_retriever(store,*,threshold=.7):
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.documents import Document
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from l0_memory.embedding_interface.base import EmbeddingBase
    class GeometryFixture(EmbeddingBase):
        """Known storage geometry only; never registered as a benchmark encoder."""
        def embed_query(self,text):return [1.,0.,0.,0.]
        def embed_documents(self,texts):return [self.embed_query(x) for x in texts]
        def embed_batch(self,texts):return self.embed_documents(texts)
        def embed(self,text):return self.embed_query(text)
    class Wrapper:
        def __init__(self,es):self.es=es
    settings=SimpleNamespace(ES_INDEX_TOPICAL_L0=store.index,RAG_RETRIEVAL_MODE='keyword_only',RAG_CORE_FACT_TOP_K=5,RAG_CONCLUSION_TOP_K=30,
        RAG_CORE_FACT_KEYWORD_THRESHOLD=0,RAG_CONCLUSION_KEYWORD_THRESHOLD=1.,RAG_CORE_FACT_VECTOR_THRESHOLD=.3,RAG_CONCLUSION_VECTOR_THRESHOLD=.3,
        retrieval_similar_threshold=threshold,vector_search_limit_per_entity=5,retrieval_top_k=3,L1_USER_ID_WHITELIST=[])
    logger=logging.getLogger('real_db_native');logger.disabled=True
    env=dict(List=List,Dict=Dict,Any=Any,Optional=Optional,logger=logger,settings=settings,BaseRetriever=BaseRetriever,
        CallbackManagerForRetrieverRun=CallbackManagerForRetrieverRun,Document=Document,ElasticsearchClient=Wrapper,EmbeddingBase=EmbeddingBase,
        Neo4jGraph=object,json=json,asyncio=asyncio,time=__import__('time'),L2_RETRIEVAL_TIMEOUT=120.)
    for path,name in [('l0_memory/rag_system/elasticsearch_retriever.py','ElasticsearchRetriever'),('l0_memory/rag_system/rag_server.py','RagServer'),
        ('l1_memory/graphs/graph_retrieval.py','GraphRetriever')]:
        source=ROOT/path;cls=next(n for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n,ast.ClassDef) and n.name==name)
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),env)
    embed=GeometryFixture({});rag=env['RagServer'].__new__(env['RagServer']);rag.es_client=Wrapper(store.es);rag.recency_size=5
    rag.retriever=env['ElasticsearchRetriever'](es_client=rag.es_client,embedding_client=embed,llm_client=None,top_k=5)
    graph=env['GraphRetriever'](store.graph_client,None,embed,SimpleNamespace(graph_store=SimpleNamespace(config=SimpleNamespace(base_label=False))))
    class L0:
        def retrieve_recency(self,user,role):
            store.barrier(user)
            result=rag.get_recency_context(user,role)
            # Released RagServer omits parent_created_at for recency, although
            # the unchanged L2 formatter requires it. Explicit compatibility
            # repair reads the timestamp from the same real ES documents.
            hits=store.es.search(index=store.index,size=rag.recency_size,
                query={'bool':{'filter':[{'term':{'metadata.user_id':user}},{'term':{'metadata.role_id':role}}]}},
                sort=[{'metadata.created_at':'desc'}],_source=['metadata.created_at','atomic_units.unit_id'])['hits']['hits']
            dates={u['unit_id']:h['_source']['metadata']['created_at'] for h in hits for u in h['_source']['atomic_units']}
            return [{**u,'parent_created_at':dates[u['unit_id']]} for u in result]
        def retrieve_relevance(self,user,role,query,keywords):store.barrier(user);return rag.get_relevance_context(user,role,query,keywords)
    class L1:
        def retrieve(self,user,role,queries):store.barrier(user);return graph.extract_knowledge(queries,{'user_id':user,'role_id':role})
    from .rgmem_adapter import load_original_l2
    return load_original_l2(L0(),L1()),rag,graph
