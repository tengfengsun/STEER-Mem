"""Transport safety unit tests only, not real benchmark evidence."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from steer_mem.persona_generation import profile_completion,PersonaGenerator,ProfileGenerationBlocked,plan_profile_batches,bounded_profile

class API:
    model='unit-test'
    def __init__(self,folder,responses):self.folder=Path(folder);self.responses=iter(responses);self.calls=[]
    def call(self,*args,**kw):self.calls.append((args,kw));return next(self.responses)

def response(text,reason='stop'):
    return {'id':'fixture','choices':[{'finish_reason':reason,'message':{'content':text}}]}

class ProfileTransportTests(unittest.TestCase):
    def test_length_escalates_without_changing_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{','length'),response('{"profile":[]}')])
            self.assertEqual(profile_completion(api,'same evidence'),{'profile':[]})
            self.assertEqual([x[1]['max_tokens'] for x in api.calls],[2048,4096]);self.assertEqual(api.calls[0][0],api.calls[1][0])
    def test_non_length_invalid_json_has_bounded_distinct_cache_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{')]*3)
            with self.assertRaises(ProfileGenerationBlocked):profile_completion(api,'same evidence')
            self.assertEqual(len(api.calls),3);self.assertEqual(len({x[1]['cache_scope'] for x in api.calls}),3)
    def test_text_only_does_not_write_graph_and_gold_cannot_be_supplied(self):
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{"profile":[{"claim":"Alice prefers tea","evidence_ids":["m1"]}]}')])
            store=SimpleNamespace(text_only=True,graph_only=False,barrier=lambda u:None,
                rows=lambda u:[SimpleNamespace(memory_id='m1',text='Alice prefers tea',slot='personalized',observed_time='2026-01-01')])
            # No graph_client at all: any accidental graph write fails the test.
            g=PersonaGenerator(store,api,folder);profile=g.run_batch_processing('alice')
            self.assertEqual(g.run_batch_processing('alice'),profile);self.assertEqual(len(api.calls),1)
    def test_unobserved_citation_still_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{"profile":[{"claim":"x","evidence_ids":["unseen"]}]}')]*3)
            with self.assertRaises(ValueError):bounded_profile(api,[{'id':'real','text':'observed fact'}])
            self.assertEqual(len(api.calls),3)

    def test_bounded_batches_cover_every_id_and_merge_deterministically(self):
        evidence=[{'id':str(i),'text':'Observed fact '+str(i),'observed_time':str(i).zfill(3)} for i in range(35)]
        batches=plan_profile_batches(evidence);self.assertEqual([len(b) for b in batches],[16,16,3])
        self.assertEqual({e['id'] for b in batches for e in b},{e['id'] for e in evidence})
        with tempfile.TemporaryDirectory() as folder:
            responses=[response(json.dumps({'profile':[{'claim':'shared exact claim','evidence_ids':[e['id'] for e in b]}]})) for b in batches]
            api=API(folder,responses);profile=bounded_profile(api,evidence)
            self.assertEqual(len(profile['profile']),1);self.assertEqual(set(profile['profile'][0]['evidence_ids']),{e['id'] for e in evidence})
            self.assertTrue(all(call[1]['max_tokens']==2048 for call in api.calls))

    def test_truncation_splits_without_losing_evidence_or_accepting_invalid_ids(self):
        evidence=[{'id':'a','text':'A'},{'id':'b','text':'B'}]
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{','length'),response('{"profile":[{"claim":"A","evidence_ids":["a"]}]}'),response('{"profile":[{"claim":"B","evidence_ids":["b"]}]}')])
            self.assertEqual(len(bounded_profile(api,evidence)['profile']),2)
            self.assertEqual(len(api.calls),3)
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{','length')])
            with self.assertRaises(ProfileGenerationBlocked):bounded_profile(api,[{'id':'a','text':'A'}])

    def test_unobserved_citation_in_one_batch_blocks_complete_profile(self):
        evidence=[{'id':str(i),'text':'fact'} for i in range(17)]
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{"profile":[]}')]+[response('{"profile":[{"claim":"wrong","evidence_ids":["outside-prefix"]}]}')]*3)
            with self.assertRaises(ProfileGenerationBlocked):bounded_profile(api,evidence)
    def test_citation_retry_keeps_prompt_and_accepts_only_observed_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            api=API(folder,[response('{"profile":[{"claim":"x","evidence_ids":["typo"]}]}'),response('{"profile":[{"claim":"x","evidence_ids":["real"]}]}')])
            result=profile_completion(api,'unchanged evidence',{'real'})
            self.assertEqual(result['profile'][0]['evidence_ids'],['real']);self.assertEqual(api.calls[0][0],api.calls[1][0])
