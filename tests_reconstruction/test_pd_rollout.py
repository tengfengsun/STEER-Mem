import tempfile,unittest
from pathlib import Path
from eval_pd import run_controls

class PersonaRolloutTests(unittest.TestCase):
    def test_pd_comes_from_engine_operations(self):
        with tempfile.TemporaryDirectory() as folder:
            report=run_controls(Path(folder)/'run')
            self.assertIn('actual_reconstruction_engine',report['kind'])
            rule=report['results']['rule_only'];frozen=report['results']['frozen_after_two']
            self.assertEqual(frozen['PD_initial'],0.)
            self.assertEqual(frozen['latest_preference_accuracy'],1.) # final reversion matches the old state by chance
            switch=next(x for x in rule['trajectory'] if x['case']=='durable_switch')
            frozen_switch=next(x for x in frozen['trajectory'] if x['case']=='durable_switch')
            self.assertTrue(switch['correct']);self.assertFalse(frozen_switch['correct'])
            self.assertEqual(switch['action'],'Update');self.assertEqual(switch['centroid'],[0.,1.])
            self.assertEqual(rule['store']['pending'],0)
            self.assertEqual(report['api_calls'],0)

if __name__=='__main__':unittest.main()
