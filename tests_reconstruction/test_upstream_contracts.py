import ast,logging,unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List,Dict,Optional,Any
import json
from steer_mem.real_store import RealRGMemStore
from steer_mem.operations import Memory

ROOT=Path(__file__).resolve().parents[1]

class UpstreamContracts(unittest.TestCase):
    def graph_retriever(self):
        path=ROOT/'l1_memory/graphs/graph_retrieval.py'
        cls=next(x for x in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(x,ast.ClassDef) and x.name=='GraphRetriever')
        env=dict(List=List,Dict=Dict,Optional=Optional,Any=Any,Neo4jGraph=object,json=json,logger=logging.getLogger('contract'),
            settings=SimpleNamespace(retrieval_similar_threshold=.7,vector_search_limit_per_entity=3,retrieval_top_k=3,L1_USER_ID_WHITELIST=[]))
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),'exec'),env)
        return env['GraphRetriever'](None,None,SimpleNamespace(embed_batch=lambda names:[[1.,0.] for n in names]),SimpleNamespace(graph_store=SimpleNamespace(config=SimpleNamespace(base_label=False))))
    def test_native_retrieval_requires_field_list(self):
        r=self.graph_retriever();query,params=r._build_cypher_query_parts([{'name':'tea','retrieve':['history','summary']}],{'user_id':'alice','role_id':1})
        self.assertIsInstance(params['unwind_params'][0]['retrieve'],list)
        self.assertEqual(params['threshold'],.7);self.assertIn('"summary" IN query.retrieve',query)
    def test_native_formatter_consumes_promoted_summary(self):
        r=self.graph_retriever()
        out=r._format_results([{'query_name':'tea','requested':['summary'],'results':[{'elementId':'1','node_properties':{'name':'tea'},'similarity':.9,'h_c_data':[],
            'summary_data':[{'name':'tea','summary':'Alice permanently prefers tea','last_update':'2026-01-01'}]}]}])
        self.assertEqual(out['tea']['summaries'][0]['summary'],'Alice permanently prefers tea')
    def test_real_semantic_projection_is_scoped_and_evidence_based(self):
        calls=[]
        graph=SimpleNamespace(query=lambda query,params:(calls.append((query,params)) or [{'changed':1}]))
        store=RealRGMemStore.__new__(RealRGMemStore);store.memory_graph=SimpleNamespace(graph=graph)
        m=Memory('m','steer_reconstruction_test:alice','prefers tea',[1.,0.],'Alice','likes','tea','2026-01-01T00:00:00+00:00','2026-01-01T00:00:00+00:00',slot='personalized')
        scope={'user_id':m.user_id,'role_id':1};store.apply_state_semantics([m],scope)
        query,params=calls[0];self.assertIn('SteerPersonalized',query);self.assertIn('apoc.convert.fromJsonMap',query)
        self.assertEqual(params['memory_id'],'m');self.assertEqual(params['user_id'],m.user_id)
        self.assertIn('target.summary=$text',query)
    def test_no_derived_promotion_for_contextual_state(self):
        calls=[];store=RealRGMemStore.__new__(RealRGMemStore);store.memory_graph=SimpleNamespace(graph=SimpleNamespace(query=lambda *a,**kw:calls.append(a)))
        m=Memory('m','u','tea',[1.,0.],'Alice','likes','tea','2026-01-01T00:00:00+00:00','2026-01-01T00:00:00+00:00',slot='contextual')
        store.apply_state_semantics([m],{'user_id':'u','role_id':1});self.assertEqual(calls,[])

if __name__=='__main__':unittest.main()
