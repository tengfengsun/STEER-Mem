import unittest,torch
from eval_pd import metrics,counterexample
from audit_avg import audit
from steer_mem.evaluation import aggregate
from steer_mem.scores import window_persistence_v1

class EvaluationTests(unittest.TestCase):
    def test_valid_persona_change(self):
        data=counterexample();f=data['frozen'];a=data['correct_adaptation']
        self.assertLess(f['PD_initial'],a['PD_initial']);self.assertGreater(f['gold_aligned_drift'],a['gold_aligned_drift'])
        self.assertEqual(f['adaptation'],0);self.assertEqual(a['adaptation'],1)
    def test_missing_gold_not_invented(self):
        r=metrics([[1.,0.],[0.,1.]],[None,None],['fixed','fixed'])
        self.assertIsNone(r['gold_aligned_drift']);self.assertEqual(r['gold_coverage'],0)
        with self.assertRaises(ValueError):metrics([[1.,0.],[0.,1.]],[None,None],['a','b'])
    def test_avg_convex_hull(self):
        r=audit([46.53,45.78,42.10,46.43],51.32)
        self.assertFalse(r['convex_hull_pass']);self.assertEqual(r['reported'],51.32)
        self.assertFalse(audit([49.16,47.90,47.84,50.11],53.93)['convex_hull_pass'])
    def test_real_micro_denominator(self):
        rows=[{'conversation_id':'x','question_id':str(i),'condition_id':'one','question_type':'a' if i==0 else 'b','judge_score':1 if i==0 else 0} for i in range(4)]
        result=aggregate(rows);self.assertEqual(result['micro'],25);self.assertEqual(result['macro'],50)
        rows[-1]['condition_id']='different_backbone'
        with self.assertRaises(ValueError):aggregate(rows)
    def test_low_variance_not_low_persistence(self):
        U=torch.eye(2,dtype=torch.float64)
        windows=[[torch.tensor([1.,.4],dtype=torch.float64)] for _ in range(4)]
        history=[(U,[True,True]) for _ in range(4)]
        s=window_persistence_v1(U,torch.tensor([.8,.16]),1.,windows,history)
        self.assertLess(s['E'][1],s['E'][0]);self.assertEqual(s['C'][1],1.)
        self.assertEqual(s['D'][1],0.)
    def test_short_burst_not_cross_window(self):
        U=torch.eye(2,dtype=torch.float64)
        windows=[[torch.tensor([0.,1.],dtype=torch.float64)] for _ in range(3)]+[[torch.tensor([1.,0.],dtype=torch.float64)]*40]
        history=[(U,[True,True]) for _ in range(4)]
        r=window_persistence_v1(U,torch.ones(2),2.,windows,history)
        self.assertEqual(r['C'][0],.25)

if __name__=='__main__':unittest.main()
