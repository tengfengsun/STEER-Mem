import tempfile,unittest
import torch
from steer_mem.encoders import mock_encoder
from steer_mem.operations import Memory,Plan
from steer_mem.consistency import ConsistentStore
from steer_mem.engine import Engine

class SummaryTests(unittest.TestCase):
    def test_policy_has_causal_summary_plan_and_matched_alignment(self):
        enc=mock_encoder(16)
        def memory(id,relation,value,day):
            text=f'Alice {relation} {value}';ts=f'2026-01-{day:02d}T00:00:00+00:00'
            return Memory(id,'alice',text,enc(text).tolist(),'Alice',relation,value,ts,ts)
        with tempfile.TemporaryDirectory() as folder:
            store=ConsistentStore(folder)
            for i,(relation,value) in enumerate([('prefers','tea'),('works_as','engineer'),('lives_in','Paris')]):
                m=memory(str(i),relation,value,i+1);store.execute(Plan('seed'+str(i),'Add','INSERT',m))
            engine=Engine(enc,store,rule_only=True)
            # Maintenance over already committed evidence is permitted.
            incoming=memory('2','lives_in','Paris',3);row=engine.ingest(incoming)
            self.assertEqual(row['selected'],'Summary');self.assertIn('Summary',row['allowed'])
            summary=store.get('alice','2:summary');self.assertEqual(summary.slot,'summary')
            self.assertIn('engineer',summary.text);self.assertEqual(set(summary.evidence_ids)-{'2:summary'},{'0','1','2'})
            self.assertTrue(torch.equal(engine.trainer.align_texts[-1],enc(summary.text)))
            self.assertTrue(torch.equal(engine.trainer.embeddings[-1],enc(incoming.text)))
            store.audit('alice')

    def test_summary_cannot_displace_unseen_observation_or_clear_profile(self):
        enc=mock_encoder(16)
        def memory(id,relation,value,day,slot='episodic'):
            text=f'Alice {relation} {value}';ts=f'2026-01-{day:02d}T00:00:00+00:00'
            return Memory(id,'alice',text,enc(text).tolist(),'Alice',relation,value,ts,ts,slot=slot,evidence_ids=(id+':source',))
        with tempfile.TemporaryDirectory() as folder:
            store=ConsistentStore(folder)
            for i,(r,v) in enumerate([('prefers','tea'),('works_as','engineer'),('lives_in','Paris')]):
                store.execute(Plan('seed'+str(i),'Add','INSERT',memory(str(i),r,v,i+1,'personalized' if i==0 else 'episodic')))
            engine=Engine(enc,store,rule_only=True)
            for n in range(4,10):
                incoming=memory('new'+str(n),'new_relation_'+str(n),'new_fact_'+str(n),n)
                result=engine.ingest(incoming)
                self.assertNotIn('Summary',result['allowed'])
                self.assertEqual(result['selected'],'Add')
                self.assertEqual(store.get('alice',incoming.memory_id).text,incoming.text)
            self.assertEqual(store.get('alice','0').slot,'personalized')
            self.assertEqual(store.get('alice','0').value,'tea')
            store.audit('alice')

if __name__=='__main__':unittest.main()
