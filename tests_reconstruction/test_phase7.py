import tempfile,unittest,torch
from pathlib import Path
from dataclasses import replace
from steer_mem.encoders import mock_encoder
from steer_mem.consistency import ConsistentStore
from steer_mem.operations import Memory,Plan
from steer_mem.engine import Engine
from eval_pd import run_controls

class Phase7Tests(unittest.TestCase):
    def test_original_gold_reversion_recovers_known_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            report=run_controls(Path(folder)/'pd')
            for variant in ('rule_only','learned'):
                row=report['results'][variant]
                self.assertEqual(row['latest_preference_accuracy'],1.)
                self.assertEqual(row['adaptation'],1.)
                self.assertEqual(row['trajectory'][-1]['gold_profile_values'],['tea'])
                self.assertEqual(row['trajectory'][-1]['predicted_profile_values'],['tea'])
                self.assertEqual(row['trajectory'][-1]['action'],'Update')
                self.assertIsNone(row['PD_initial']) # revocation still yields an empty stage; no fabricated zero
    def test_summary_invalidates_with_source_revision(self):
        enc=mock_encoder(16)
        def memory(id,value,day,slot='episodic'):
            text='Alice prefers '+value;ts=f'2026-01-{day:02d}T00:00:00+00:00'
            return Memory(id,'alice',text,enc(text).tolist(),'Alice','prefers',value,ts,ts,slot=slot)
        with tempfile.TemporaryDirectory() as folder:
            s=ConsistentStore(folder);s.execute(Plan('a','Add','INSERT',memory('a','tea',1)))
            s.execute(Plan('sum','Summary','INSERT',memory('sum','tea',2),evidence_ids=('a','source-history')))
            s.execute(Plan('update','Update','UPDATE',memory('b','coffee',3),'a',expected_version=1))
            self.assertTrue(s.get('alice','sum').tombstone);s.audit('alice')
            self.assertNotIn('sum',[r.memory_id for r in s.rows('alice')])
    def test_new_trait_is_not_immediately_promoted(self):
        enc=mock_encoder(16)
        with tempfile.TemporaryDirectory() as folder:
            e=Engine(enc,ConsistentStore(folder),rule_only=True)
            ts='2026-01-01T00:00:00+00:00';text='Alice prefers tea'
            e.ingest(Memory('first','alice',text,enc(text).tolist(),'Alice','prefers','tea',ts,ts,conflict_flag=True))
            self.assertEqual(e.tracker.partition.stable.shape[1],0)
            self.assertEqual(e.store.rows('alice')[0].slot,'episodic')
    def test_cross_topic_and_late_evidence_preserve_current_preference(self):
        enc=mock_encoder(16)
        with tempfile.TemporaryDirectory() as folder:
            s=ConsistentStore(folder);e=Engine(enc,s,rule_only=True)
            def m(id,relation,value,valid,observed):
                text=f'Alice {relation} {value}'
                return Memory(id,'alice',text,enc(text).tolist(),'Alice',relation,value,f'2026-01-{valid:02d}T00:00:00+00:00',f'2026-01-{observed:02d}T00:00:00+00:00',conflict_flag=True)
            first=replace(m('profile','prefers','tea',5,5),slot='personalized')
            s.execute(Plan('initial','Add','INSERT',first))
            e.ingest(m('travel','visited','Paris',6,6))
            self.assertEqual(s.get('alice','profile').value,'tea')
            e.ingest(m('late','prefers','coffee',2,7))
            self.assertEqual(s.get('alice','profile').value,'tea')
            e.ingest(m('withdraw','prefers','__revoked__',8,8))
            self.assertTrue(s.get('alice','profile').tombstone)
            e.ingest(m('withdraw-again','prefers','__revoked__',9,9))
            self.assertFalse(any(r.slot=='personalized' for r in s.rows('alice')))
    def test_paid_flag_cannot_enable_unsafe_full_scope_rebuild(self):
        from steer_mem.real_store import RealRGMemStore
        with self.assertRaisesRegex(RuntimeError,'Full-scope rebuild disabled'):
            RealRGMemStore('unused',es=None,memory_graph=None,index='steer_reconstruction_x',namespace='steer_reconstruction_x',execute_real=True)
    def test_QA_barrier_precedes_L2_exception_swallowing(self):
        enc=mock_encoder(16)
        with tempfile.TemporaryDirectory() as folder:
            s=ConsistentStore(folder);e=Engine(enc,s,rule_only=True)
            ts='2026-01-01T00:00:00+00:00';text='Alice prefers tea'
            m=Memory('pending','alice',text,enc(text).tolist(),'Alice','prefers','tea',ts,ts)
            s.fail_graph_once=True
            with self.assertRaises(OSError):s.execute(Plan('pending','Add','INSERT',m))
            with self.assertRaisesRegex(RuntimeError,'Pending memory'):e.query('tea','alice')
            self.assertNotIn('original_rgmem_l2',e.trace)

if __name__=='__main__':unittest.main()
