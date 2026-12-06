from pathlib import Path
from dataclasses import replace
import json,tempfile,unittest,torch
from steer_mem.encoders import mock_encoder
from steer_mem.operations import Memory,Plan
from steer_mem.consistency import ConsistentStore
from steer_mem.engine import Engine
from steer_mem.pseudo_labels import evidence_plans
from steer_mem.tracker import Tracker,TrackerConfig
from steer_mem.ledger import Ledger,real_guard

class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.store=ConsistentStore(self.tmp.name);self.enc=mock_encoder(16)
    def tearDown(self):self.tmp.cleanup()
    def memory(self,id='m1',text='Alice prefers tea',value='tea',day=1,**kw):
        return Memory(id,'alice',text,self.enc(text).tolist(),'Alice','prefers',value,f'2026-01-{day:02d}T00:00:00+00:00',f'2026-01-{day:02d}T00:00:00+00:00',**kw)
    def plan(self,action,m,target=None,version=None,evidence=()):
        primitive={'Keep':'DISCARD','Add':'INSERT','Merge':'MERGE','Delete':'DISCARD','Summary':'INSERT' if target is None else 'UPDATE'}.get(action,'UPDATE')
        return Plan(m.memory_id+':'+action,action,primitive,m,target,'incoming_only' if action=='Keep' else 'tombstone' if action=='Delete' else '',version,evidence,'synthetic action fixture')
    def test_all_eight_actions(self):
        m=self.memory();self.store.execute(self.plan('Add',m));self.store.audit('alice')
        self.store.execute(self.plan('Keep',self.memory('noise')));self.assertIsNone(self.store.get('alice','noise'))
        self.store.execute(self.plan('Update',self.memory('correction',value='coffee',text='Alice prefers coffee',day=2),'m1',1,('correction',)));self.store.audit('alice')
        self.store.execute(self.plan('Merge',self.memory('repeat',value='coffee',text='Alice chooses coffee',day=3),'m1',2,('repeat',)));self.store.audit('alice')
        self.store.execute(self.plan('Promote',self.memory('stable',day=4),'m1',3,('stable',)));self.store.audit('alice')
        self.assertEqual(self.store.get('alice','m1','graph').slot,'personalized')
        self.store.execute(self.plan('Demote',self.memory('temporary',day=5),'m1',4,('temporary',)));self.store.audit('alice')
        self.assertEqual(self.store.get('alice','m1','graph').slot,'contextual')
        self.store.execute(self.plan('Summary',self.memory('summary',day=6),evidence=('m1','repeat')));self.store.audit('alice')
        self.assertEqual(self.store.get('alice','summary').slot,'summary')
        self.store.execute(self.plan('Delete',self.memory('revocation',day=7),'m1',5,('revocation',)));self.store.audit('alice')
        self.assertTrue(self.store.get('alice','m1').tombstone)
        self.assertNotIn('m1',[r.memory_id for r in self.store.rows('alice','graph')])
    def test_text_graph_failure(self):
        plan=self.plan('Add',self.memory());self.store.fail_graph_once=True
        with self.assertRaises(OSError):self.store.execute(plan)
        self.assertEqual(self.store.pending('alice'),1)
        with self.assertRaises(RuntimeError):self.store.rows('alice')
        recovered=ConsistentStore(self.tmp.name);recovered.recover('alice');recovered.audit('alice')
        self.assertTrue(recovered.execute(plan)['idempotent']);self.assertEqual(len(recovered.rows('alice')),1)
    def test_scope_and_stale_versions(self):
        self.store.execute(self.plan('Add',self.memory()))
        with self.assertRaises(ValueError):self.store.execute(self.plan('Update',self.memory('bad',day=2),'m1',10))
        other=replace(self.memory('other',day=2),user_id='bob')
        with self.assertRaises(ValueError):self.store.execute(self.plan('Delete',other,'m1',1,('other',)))
        self.assertEqual(self.store.pending('alice'),0);self.store.audit('alice')
    def test_no_future_label_leakage(self):
        memory=self.memory();t=Tracker(TrackerConfig(d=16,k=4));z=self.enc(memory.text)
        a=evidence_plans(memory,[],t.partition,z)
        b=evidence_plans(memory,[],t.partition,z)
        self.assertEqual(a[0],b[0]);self.assertEqual(a[0],'Add')
        with self.assertRaises(TypeError):evidence_plans(memory,[],t.partition,z,target_answer='forbidden')
    def test_eval_routes_to_steer(self):
        e=Engine(self.enc,self.store,rule_only=True)
        e.ingest(self.memory());context=e.query('tea','alice')
        for key in ('tracker','policy','operation_adapter','original_rgmem_l2','rgmem_l0_relevance','rgmem_l1_relevance'):self.assertIn(key,e.trace)
        self.assertIn('tea',context);self.assertIn('Knowledge Graph',context)
    def test_learned_logits_used(self):
        e=Engine(self.enc,self.store);row=e.ingest(self.memory())
        self.assertIsNotNone(row['logits']);self.assertEqual(len(row['logits']),8)
        allowed=row['allowed'];best=max(allowed,key=lambda a:row['logits'][('Keep','Add','Update','Merge','Delete','Summary','Promote','Demote').index(a)])
        self.assertEqual(row['selected'],best)
    def test_text_graph_ablation_writes(self):
        for text_only,graph_only in ((True,False),(False,True)):
            with tempfile.TemporaryDirectory() as folder:
                s=ConsistentStore(folder,text_only=text_only,graph_only=graph_only)
                e=Engine(self.enc,s,rule_only=True,text_only=text_only,graph_only=graph_only);e.ingest(self.memory())
                self.assertEqual(len(s.rows('alice','graph')),0 if text_only else 1)
                self.assertEqual(len(s.rows('alice','text')),0 if graph_only else 1);s.audit('alice')
    def test_api_cost_logged(self):
        p=Path(self.tmp.name)/'ledger';l=Ledger(p)
        l.api(provider='mock',model='fixture',version='1',stage='qa',usage={'input':3,'output':2},rate_source='synthetic-not-billing')
        r=json.loads(p.read_text());self.assertFalse(r['cost_known']);self.assertIsNone(r['actual_cost'])
        with self.assertRaises(RuntimeError):real_guard(False)
    def test_upstream_unmodified(self):
        import hashlib
        root=Path(__file__).resolve().parents[1]
        manifest=json.loads((root/'reports/upstream_manifest.json').read_text())
        for name,digest in manifest.items():self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest,name)

if __name__=='__main__':unittest.main()
