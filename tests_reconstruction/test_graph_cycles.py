"""Pure scheduling tests; real DB recovery must be verified separately."""
import unittest,json
from steer_mem.graph_cycles import sink_cycles,edge_evidence


class CycleTests(unittest.TestCase):
    def test_actual_four_node_pattern_and_upstream_parent(self):
        edges={'user':['identity','values'],'identity':['values','self','identity'],'values':['philosophy','self','values'],'self':['identity'],'philosophy':['identity']}
        self.assertEqual(sink_cycles(edges),[['identity','philosophy','self','values']])
        self.assertEqual(sink_cycles(dict(reversed(list(edges.items())))),sink_cycles(edges))
    def test_no_breaking_dependency_on_external_dirty_child(self):
        self.assertEqual(sink_cycles({'a':['b'],'b':['a','c'],'c':[]}),[])
        self.assertEqual(sink_cycles({'a':['a']}),[['a']])
        self.assertEqual(sink_cycles({'a':['b'],'b':[]}),[])
    def test_source_evidence_order_and_latest_two(self):
        values=[json.dumps({'timestamp':str(i),'content':str(i)}) for i in range(4)]
        row={'source':'a','target':'b','edge':'e','history':values,'conclusions':[],'child_summary':'external'}
        out=json.loads(edge_evidence([row]));self.assertEqual([x['content'] for x in out['evidence'][:2]],['2','3'])
        self.assertIn('completed_external_child_summary',out['evidence'][-1])
