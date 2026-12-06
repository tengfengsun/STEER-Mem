"""No paid calls. Test original L2 error swallowing, not benchmark accuracy."""
import unittest,asyncio
from types import SimpleNamespace
from steer_mem.rgmem_adapter import load_original_l2
from steer_mem.retrieval_guard import StrictRetriever,RetrievalFailure,ObservedES,ObservedGraph,TRACE,stable_graph_result

class RetrievalGuardTests(unittest.TestCase):
    def test_original_swallowed_L1_error_now_blocks_QA(self):
        def failure(*args):raise OSError('independent fixture graph failure')
        native=load_original_l2(SimpleNamespace(retrieve_relevance=lambda *a:{'core_facts':[],'conclusions':[]}),SimpleNamespace(retrieve=failure))
        traces=[];guard=StrictRetriever(native,traces.append)
        with self.assertRaises(RetrievalFailure):asyncio.run(guard.retrieve(query='independent development query',user_id='u',role_id=1,entity_queries=[{'name':'tea','retrieve':['history']}]))
        self.assertEqual(traces[0]['status'],'error');self.assertIn('graph failure',str(traces[0]['errors']))

    def test_true_empty_results_keep_exact_original_formatter(self):
        native=load_original_l2(SimpleNamespace(retrieve_relevance=lambda *a:{'core_facts':[],'conclusions':[]}),SimpleNamespace(retrieve=lambda *a:{}))
        kwargs=dict(query='q',user_id='u',role_id=1,entity_queries=[{'name':'tea','retrieve':['history']}])
        self.assertEqual(asyncio.run(native.retrieve(**kwargs)),asyncio.run(StrictRetriever(native).retrieve(**kwargs)))

    def test_missing_user_filter_is_not_silently_accepted(self):
        token=TRACE.set({'user_id':'u','role_id':1,'errors':[],'es_queries':[]})
        try:
            es=ObservedES(SimpleNamespace(search=lambda **kw:{'hits':{'hits':[]}}))
            with self.assertRaises(RetrievalFailure):es.search(query={'match_all':{}})
            self.assertTrue(TRACE.get()['errors'])
        finally:TRACE.reset(token)

    def test_original_timeout_does_not_become_successful_empty_context(self):
        import time
        def slow(*args):time.sleep(.05);return {}
        native=load_original_l2(SimpleNamespace(retrieve_relevance=slow),SimpleNamespace(retrieve=lambda *a:{}))
        env=type(native).retrieve.__globals__;env['L2_RETRIEVAL_TIMEOUT']=.005
        with self.assertRaises(RetrievalFailure):asyncio.run(StrictRetriever(native).retrieve(query='q',user_id='u',role_id=1,entity_queries=[{'name':'tea','retrieve':['history']}]))

    def test_foreign_graph_node_is_rejected_even_with_correct_request_filter(self):
        token=TRACE.set({'user_id':'u','role_id':1,'errors':[],'graph_queries':[]})
        try:
            graph=ObservedGraph(SimpleNamespace(query=lambda *a,**kw:[{'results':[{'node_properties':{'user_id':'foreign','role_id':1}}]}]))
            with self.assertRaises(RetrievalFailure):graph.query('read',{'user_id':'u','role_id':1})
        finally:TRACE.reset(token)

    def test_swallowed_elasticsearch_exception_is_detected_outside_native_L2(self):
        def unavailable(**kwargs):raise OSError('fixture ES unavailable')
        es=ObservedES(SimpleNamespace(search=unavailable))
        def original_style(*args):
            try:es.search(query={'bool':{'filter':[{'term':{'metadata.user_id':'u'}},{'term':{'metadata.role_id':1}}]}})
            except Exception:return {}
        native=load_original_l2(SimpleNamespace(retrieve_relevance=original_style),SimpleNamespace(retrieve=lambda *a:{}))
        with self.assertRaises(RetrievalFailure):asyncio.run(StrictRetriever(native).retrieve(query='q',user_id='u',role_id=1,entity_queries=[{'name':'tea','retrieve':['history']}]))

    def test_graph_format_order_is_deterministic_without_dropping_evidence(self):
        import copy
        a={'Z':{'similarity':.8,'one_hop_details':[{'source':'Z','target':'tea','history':[{'timestamp':'2026-02','relationship_content':'B'},{'timestamp':'2026-01','relationship_content':'A'}]}]},'A':{'similarity':.8,'one_hop_details':[]}}
        b={k:copy.deepcopy(a[k]) for k in reversed(a)}
        b['Z']['one_hop_details'][0]['history'].reverse()
        self.assertEqual(stable_graph_result(a),stable_graph_result(b))
        self.assertEqual(len(stable_graph_result(a)['Z']['one_hop_details'][0]['history']),2)
