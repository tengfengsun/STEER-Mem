import unittest
import torch
from steer_mem.tracker import Tracker,TrackerConfig
from steer_mem.matching import match
from steer_mem.subspaces import Partition
from steer_mem.projection import constrained_step
from steer_mem.policy import Policy
from steer_mem.encoders import FixedEncoder,Representation,mock_encoder
from steer_mem.objectives import optimize
from steer_mem.trainer import Trainer

torch.set_num_threads(1)
class CoreTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(17)
    def test_eigen_rayleigh(self):
        t=Tracker(TrackerConfig(d=6,k=3,refresh=1,window=2))
        cov=torch.zeros(6,6,dtype=torch.float64);mean=torch.zeros(6,dtype=torch.float64)
        for z in torch.randn(12,6,dtype=torch.float64):
            mean=.9*mean+.1*z;x=z-mean;cov=.9*cov+.1*torch.outer(x,x);t.update(z)
        self.assertTrue(torch.allclose(t.cov,cov))
        val,_=torch.linalg.eigh(cov)
        self.assertAlmostEqual(float(torch.trace(t.U.T@cov@t.U)),float(val[-3:].sum()),places=10)
    def test_eigen_sign_permutation(self):
        U=torch.eye(4,dtype=torch.float64)[:,:3];v=torch.tensor([3.,2.,1.],dtype=torch.float64)
        changed=U[:,[2,0,1]]*torch.tensor([-1.,1.,-1.])
        aligned,values,info=match(U,changed,v[[2,0,1]],v)
        self.assertTrue(torch.equal(aligned,U));self.assertEqual(info['reliable'],[True]*3)
        self.assertTrue(torch.equal(values,v))
    def test_degenerate_eigenspace(self):
        U=torch.eye(3,dtype=torch.float64)[:,:2];q,_=torch.linalg.qr(torch.randn(2,2,dtype=torch.float64))
        _,_,info=match(U,U@q,torch.ones(2),torch.ones(2))
        self.assertEqual(info['reliable'],[False,False]);self.assertAlmostEqual(info['distance'],0.,places=7)
    def test_partition(self):
        U=torch.eye(5,dtype=torch.float64)[:,:3]
        p=Partition(U,torch.tensor([.8,.3,.1]));P=p.matrix();I=torch.eye(5,dtype=torch.float64)
        self.assertTrue(torch.allclose(P@P,P));self.assertTrue(torch.allclose(P@(I-P),torch.zeros_like(P)))
        self.assertEqual(p.unknown_dimension,2)
        self.assertFalse(torch.equal(I-P,p.context@p.context.T+p.residual@p.residual.T))
    def test_projected_update(self):
        policy=Policy(4);opt=torch.optim.AdamW(policy.parameters(),lr=.03,weight_decay=.1)
        U=torch.eye(4,dtype=torch.float64)[:,:2];old=policy.first.weight.detach().clone()
        before=policy(torch.ones(18,dtype=torch.float64)).detach()
        loss=policy(torch.ones(18,dtype=torch.float64)).square().sum();loss.backward()
        r=constrained_step(opt,policy.first.weight,U,[(0,4),(4,8),(8,12)])
        self.assertLess(r['constraint_residual'],1e-12)
        for a in (0,4,8):self.assertLess(float(((policy.first.weight[:,a:a+4].detach()-old[:,a:a+4])@U).norm()),1e-12)
        self.assertFalse(torch.equal(before,policy(torch.ones(18,dtype=torch.float64))))
    def test_capacity_saturation(self):
        W=torch.nn.Parameter(torch.randn(3,4,dtype=torch.float64));old=W.detach().clone()
        opt=torch.optim.AdamW([W],lr=.1,weight_decay=.3);W.square().sum().backward()
        r=constrained_step(opt,W,torch.eye(4,dtype=torch.float64),[(0,4)])
        self.assertTrue(r['saturated']);self.assertTrue(torch.equal(W,old))
    def test_cold_start_and_windows(self):
        t=Tracker(TrackerConfig(d=4,k=2,window=4,W=4,refresh=1))
        for _ in range(15):
            t.update(torch.randn(4,dtype=torch.float64));self.assertEqual(t.partition.stable.shape[1],0)
        self.assertEqual(len(t.windows),3)
    def test_loss_nonzero_grads(self):
        e=torch.randn(4,6,dtype=torch.float64);g=e+.2*torch.randn_like(e)
        for name in ('rec','cons','orth','cls','align','text'):
            m=Representation(6,3);o=torch.optim.SGD(m.parameters(),lr=.01)
            r=optimize(m,o,e,{n:float(n==name) for n in ('rec','cons','orth','cls','align','text')},positive_pairs=[(0,1)],labels=torch.tensor([0,1,2,1]),graph=g,text_labels=torch.tensor([0,1,2,3]))
            self.assertGreater(r['losses'][name],0);self.assertGreater(r['gradient_norms'][name],0)
            self.assertGreater(sum(r['updated_parameters'].values()),0)
    def test_no_random_fallback(self):
        def fail(_):raise OSError('synthetic service failure')
        enc=FixedEncoder(fail,provider='test',model='test',revision='test',dimension=4)
        with self.assertRaises(OSError):enc('abc')
        with self.assertRaises(RuntimeError):Policy(4).choose(torch.ones(18,dtype=torch.float64),['Add'])
    def test_fixed_eval_encoder(self):
        e=mock_encoder(8);before=e('stable preference');m=Representation(8,3)
        with torch.no_grad():m.Q.add_(1)
        self.assertTrue(torch.equal(before,e('stable preference')))
    def test_loss_bridge_changes_tracker(self):
        e=torch.randn(12,6,dtype=torch.float64);results={}
        for disabled in (None,'rec','cons','orth','cls','align','text'):
            torch.manual_seed(17);m=Representation(6,3);t=Trainer(m,TrackerConfig(d=6,k=3,refresh=1,window=2,W=2),{} if disabled is None else {disabled:0.})
            for i,x in enumerate(e):t.observe(x,'same-compatible-claim',x+.2*torch.arange(6,dtype=torch.float64),i%3,i%4)
            tracker,record=t.train_refresh();results[disabled]=(tracker.cov.clone(),tracker.U@tracker.U.T)
            self.assertEqual(record['reencoded_anchors'],12)
        for name in list(results)[1:]:
            self.assertGreater(float((results[name][0]-results[None][0]).norm()),1e-9,name)
            self.assertGreater(float((results[name][1]-results[None][1]).norm()),1e-10,name)
    def test_lowrank_backend_and_dense_memory(self):
        t=Tracker(TrackerConfig(d=3072,k=4,backend='dense_reference',refresh=100,window=100))
        t.update(torch.ones(3072,dtype=torch.float64))
        self.assertEqual(t.cov.numel()*t.cov.element_size(),75497472)
        low=Tracker(TrackerConfig(d=64,k=4,backend='online_lowrank',window=2,refresh=2))
        for z in torch.randn(6,64,dtype=torch.float64):low.update(z)
        self.assertTrue(torch.allclose(low.U.T@low.U,torch.eye(4,dtype=torch.float64),atol=1e-8))
        self.assertIsNone(low.cov)

if __name__=='__main__':unittest.main()
