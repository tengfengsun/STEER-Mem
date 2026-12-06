"""Scheduler failure-isolation unit tests, never benchmark evidence."""
import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tools.rebuttal_run import Run
from steer_mem.persona_generation import ProfileGenerationBlocked
from steer_mem.paid_api import BudgetStop

class IsolationTests(unittest.TestCase):
    def test_exhausted_profile_is_blocked_durably_without_fake_prediction(self):
        with tempfile.TemporaryDirectory() as folder,patch('tools.rebuttal_run.OUT',Path(folder)):
            run=Run.__new__(Run);run.config_hash='frozen';calls=[]
            def fail(*args,**kw):calls.append(args);raise ProfileGenerationBlocked('length ceiling')
            run.evaluate=fail;view=SimpleNamespace(stream_id='actual-prefix',cutoff=589)
            self.assertTrue(run.persona_smoke([(view,object())]));self.assertEqual(len(calls),1)
            marker=json.loads((Path(folder)/'personamem_smoke_blocked.json').read_text())
            self.assertFalse(marker['predictions_fabricated']);self.assertEqual(marker['status'],'BLOCKED_NO_VALID_PROFILE')
            self.assertTrue(run.persona_smoke([(view,object())]));self.assertEqual(len(calls),1)
    def test_unknown_billing_and_other_failures_still_stop(self):
        for error in (BudgetStop('uncertain billing'),ValueError('prefix protocol failure')):
            with tempfile.TemporaryDirectory() as folder,patch('tools.rebuttal_run.OUT',Path(folder)):
                run=Run.__new__(Run);run.config_hash='frozen'
                def fail(*args,**kw):raise error
                run.evaluate=fail
                with self.assertRaises(type(error)):run.persona_smoke([(object(),object())])
                self.assertFalse((Path(folder)/'personamem_smoke_blocked.json').exists())
