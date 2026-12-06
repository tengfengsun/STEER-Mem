import tempfile,unittest
from pathlib import Path
from dataclasses import replace
import torch
from steer_mem.encoders import mock_encoder
from steer_mem.consistency import ConsistentStore
from steer_mem.engine import Engine
from steer_mem.operations import Memory,Plan
from steer_mem.checkpoint import save,restore

class RegressionTests(unittest.TestCase):
    def setUp(self):self.enc=mock_encoder(16)
    def memory(self,i,text='Alice prefers tea'):
        ts=f'2026-01-{i+1:02d}T00:00:00+00:00'
        return Memory(str(i),'alice',text,self.enc(text).tolist(),'Alice','prefers','tea',ts,ts)
    def test_keep_inputs_not_lost_from_tracker(self):
        with tempfile.TemporaryDirectory() as folder:
            e=Engine(self.enc,ConsistentStore(folder),rule_only=True)
            e.ingest(self.memory(0));r=e.ingest(self.memory(1))
            self.assertEqual(r['selected'],'Keep')
            self.assertEqual(r['refresh']['reencoded_anchors'],2)
            self.assertEqual(len(e.trainer.embeddings),2)
    def test_text_only_still_trains_direction_objectives(self):
        with tempfile.TemporaryDirectory() as folder:
            e=Engine(self.enc,ConsistentStore(folder,text_only=True),rule_only=True,text_only=True)
            r=e.ingest(self.memory(0))
            self.assertIn('rec',r['refresh']['active_terms']);self.assertIn('align',r['refresh']['undefined_terms'])
            self.assertGreater(r['refresh']['gradient_norms']['rec'],0.)
    def test_update_preserves_authority_until_promote_or_demote(self):
        with tempfile.TemporaryDirectory() as folder:
            s=ConsistentStore(folder);m=replace(self.memory(0),slot='personalized')
            s.execute(Plan('add','Add','INSERT',m))
            new=replace(self.memory(1,'Alice prefers coffee'),value='coffee',conflict_flag=True)
            s.execute(Plan('update','Update','UPDATE',new,'0',expected_version=1))
            self.assertEqual(s.get('alice','0').slot,'personalized');s.audit('alice')
    def test_cross_user_tracker_and_time_rejected(self):
        for invalid in ('user','time'):
            with tempfile.TemporaryDirectory() as folder:
                e=Engine(self.enc,ConsistentStore(folder),rule_only=True);e.ingest(self.memory(1))
                m=replace(self.memory(2),user_id='bob') if invalid=='user' else self.memory(0)
                with self.assertRaises(ValueError):e.ingest(m)
    def test_checkpoint_matches_uninterrupted_next_step(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            enc=self.enc;one=Engine(enc,ConsistentStore(a));two=Engine(enc,ConsistentStore(b))
            for e in (one,two):
                e.ingest(self.memory(0));e.ingest(self.memory(1,'Alice chooses tea'))
            path=Path(b)/'checkpoint.pt';save(two,path)
            resumed=Engine(enc,ConsistentStore(b));restore(resumed,path)
            one.ingest(self.memory(2,'Alice likes tea'));resumed.ingest(self.memory(2,'Alice likes tea'))
            for x,y in zip(one.policy.parameters(),resumed.policy.parameters()):self.assertTrue(torch.equal(x,y))
            self.assertTrue(torch.equal(one.tracker.cov,resumed.tracker.cov))
            self.assertEqual(one.records[-1]['selected'],resumed.records[-1]['selected'])
    def test_checkpoint_rejects_changed_durable_store(self):
        with tempfile.TemporaryDirectory() as folder:
            e=Engine(self.enc,ConsistentStore(folder),rule_only=True);e.ingest(self.memory(0));p=Path(folder)/'checkpoint';save(e,p)
            e.ingest(self.memory(1));other=Engine(self.enc,ConsistentStore(folder),rule_only=True)
            with self.assertRaises(ValueError):restore(other,p)
    def test_engine_blocked_after_partial_database_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            s=ConsistentStore(folder);e=Engine(self.enc,s,rule_only=True);s.fail_graph_once=True
            with self.assertRaises(OSError):e.ingest(self.memory(0))
            with self.assertRaises(RuntimeError):e.ingest(self.memory(1))

if __name__=='__main__':unittest.main()
