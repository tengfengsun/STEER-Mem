import tempfile,unittest,torch
from steer_mem.encoders import FixedEncoder
from steer_mem.consistency import ConsistentStore
from steer_mem.operations import Memory
from steer_mem.engine import Engine
from steer_mem.tracker import TrackerConfig

class OnlineTests(unittest.TestCase):
    def test_protection_activates_in_complete_online_route(self):
        vectors=torch.tensor([[3.,1.,.2,.1],[3.,-1.,-.2,.1],[-3.,1.,-.2,-.1],[-3.,-1.,.2,-.1]],dtype=torch.float64)
        def encode(text):
            index=int(text.split()[-1]) if text.startswith('observation ') else 0
            return vectors[index%4]
        enc=FixedEncoder(encode,provider='synthetic',model='four_direction_control',revision='1',dimension=4)
        with tempfile.TemporaryDirectory() as folder:
            e=Engine(enc,ConsistentStore(folder),learned_adapter=False,config=TrackerConfig(d=4,k=2,window=4,refresh=4,W=2))
            for i in range(24):
                text=f'observation {i}';ts=f'2026-01-{i+1:02d}T00:00:00+00:00'
                e.ingest(Memory(str(i),'control',text,enc(text).tolist(),'user','likes','tea',ts,ts))
            ranks=[s['training'][0]['protected_rank'] for s in e.records]
            self.assertGreater(max(ranks),0)
            self.assertLess(max(s['training'][0]['constraint_residual'] for s in e.records),1e-10)
    def test_claim_conflicts_not_positive_pairs(self):
        from steer_mem.encoders import Representation
        from steer_mem.trainer import Trainer
        t=Trainer(Representation(4,2),TrackerConfig(d=4,k=2))
        t.observe(torch.tensor([1.,2.,3.,4.],dtype=torch.float64),('user','likes','tea'),torch.ones(4,dtype=torch.float64),2,0)
        t.observe(torch.tensor([4.,3.,2.,1.],dtype=torch.float64),('user','likes','coffee'),torch.ones(4,dtype=torch.float64),2,0)
        _,r=t.train_refresh();self.assertIn('cons',r['undefined_terms'])

if __name__=='__main__':unittest.main()
