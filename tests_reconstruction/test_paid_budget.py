"""Mocked transport tests ONLY for budget safety; not experiment evidence."""
import tempfile,unittest,os
from unittest.mock import patch
from pathlib import Path
from dataclasses import replace
from steer_mem.paid_api import PaidAPI,BudgetStop,LLM
from steer_mem.protocol_data import locomo_views
from steer_mem.real_protocol import converted
from steer_mem.encoders import mock_encoder
from steer_mem.engine import Engine
from steer_mem.consistency import ConsistentStore
from steer_mem.operations import Memory,Plan
class Response:
    status_code=200
    def json(self):return {'model':'deepseek-flash','usage':{'prompt_tokens':10,'completion_tokens':2},'choices':[{'message':{'content':'OK'}}]}
class PaidBudgetTests(unittest.TestCase):
    def test_invalid_json_retry_is_bounded_charged_and_cached(self):
        import json
        class ToolResponse(Response):
            def __init__(self,args):self.args=args
            def json(self):
                b=super().json();b['choices'][0]['message']={'tool_calls':[{'function':{'name':'extract','arguments':self.args}}]};return b
        with tempfile.TemporaryDirectory() as folder,patch('steer_mem.paid_api.requests.post',side_effect=[ToolResponse('{"name": "User", "abstract"}'),ToolResponse('{"name":"User","type":"abstract"}')]) as request:
            api=PaidAPI(folder,'deepseek-flash');adapter=LLM(api,'graph_construction');messages=[{'role':'user','content':'actual request placeholder'}]
            result=adapter.generate_response(messages)
            self.assertEqual(result['tool_calls'][0]['arguments']['type'],'abstract')
            self.assertEqual(adapter.generate_response(messages),result);self.assertEqual(request.call_count,2)
            self.assertEqual(api.errors,0)
            with api.connect() as db:self.assertEqual(db.execute("SELECT count(*) FROM calls WHERE status='ok'").fetchone()[0],2)
            logs=[json.loads(x) for x in (Path(folder)/'invalid_json_responses.jsonl').read_text().splitlines()]
            self.assertEqual(len(logs),2);self.assertEqual(request.call_args_list[0].kwargs['json'],request.call_args_list[1].kwargs['json'])
        with tempfile.TemporaryDirectory() as folder,patch('steer_mem.paid_api.requests.post',return_value=ToolResponse('{')) as request:
            api=PaidAPI(folder,'deepseek-flash')
            with self.assertRaises(json.JSONDecodeError):LLM(api,'graph_construction').generate_response(messages)
            self.assertEqual(request.call_count,3);self.assertEqual(api.errors,1)
    def setUp(self):
        self.env=patch.dict(os.environ,{'DEEPSEEK_API_KEY':'unit-test-placeholder-never-sent'});self.env.start();self.addCleanup(self.env.stop)
    def test_cap_rejects_before_network(self):
        with tempfile.TemporaryDirectory() as folder,patch('steer_mem.paid_api.requests.post') as request:
            api=PaidAPI(folder,'deepseek-flash',limit=.000001)
            with self.assertRaises(BudgetStop):api.call('test',[{'role':'user','content':'hello'}])
            request.assert_not_called()
    def test_success_resume_cache_does_not_repeat_call(self):
        with tempfile.TemporaryDirectory() as folder,patch('steer_mem.paid_api.requests.post',return_value=Response()) as request:
            a=PaidAPI(folder,'deepseek-flash');x=a.call('test',[{'role':'user','content':'hello'}])
            b=PaidAPI(folder,'deepseek-flash');self.assertEqual(x,b.call('test',[{'role':'user','content':'hello'}]));self.assertEqual(request.call_count,1)
            self.assertGreater(b.summary()['cost_upper_usd'],0)
    def test_timeout_reservation_blocks_other_paid_calls(self):
        with tempfile.TemporaryDirectory() as folder,patch('steer_mem.paid_api.requests.post',side_effect=TimeoutError('transport failed')) as request:
            a=PaidAPI(folder,'deepseek-flash')
            with self.assertRaises(TimeoutError):a.call('test',[{'role':'user','content':'hello'}])
            b=PaidAPI(folder,'deepseek-flash')
            with self.assertRaises(BudgetStop):b.call('other',[{'role':'user','content':'new'}])
            self.assertEqual(request.call_count,1);self.assertGreater(b.summary()['cost_upper_usd'],0)
    def test_budget_cannot_silently_expand(self):
        with tempfile.TemporaryDirectory() as folder:
            PaidAPI(folder,'deepseek-flash',limit=1)
            with self.assertRaises(ValueError):PaidAPI(folder,'deepseek-flash',limit=50)
    def test_official_clock_speaker_caption_conversion(self):
        root=Path(__file__).resolve().parents[1];view,_=next(locomo_views(root/'data/official/locomo/data/locomo10.json','pinned'))
        turns=converted(view);self.assertEqual(len(turns),len(view.messages));self.assertEqual(len({t['user_name'] for t in turns}),2)
        self.assertTrue(all('HUMAN speaker' in t['content'] for t in turns))
        for t in turns:
            if t['source_frame']['caption']:self.assertIn(t['source_frame']['caption'],t['content'])
    def test_without_update_really_preserves_old_fact(self):
        enc=mock_encoder(16)
        with tempfile.TemporaryDirectory() as folder:
            store=ConsistentStore(folder);text='Alice prefers tea';ts='2026-01-01T00:00:00+00:00'
            m=Memory('a','alice',text,enc(text).tolist(),'Alice','prefers','tea',ts,ts,slot='personalized')
            store.execute(Plan('a','Add','INSERT',m));e=Engine(enc,store,rule_only=True,disabled_actions=('Update',))
            text='Alice now prefers coffee';new=replace(m,memory_id='b',text=text,embedding=enc(text).tolist(),value='coffee',conflict_flag=True,valid_time='2026-01-02T00:00:00+00:00',observed_time='2026-01-02T00:00:00+00:00')
            result=e.ingest(new);self.assertEqual(result['selected'],'Keep');self.assertEqual(store.get('alice','a').value,'tea')
