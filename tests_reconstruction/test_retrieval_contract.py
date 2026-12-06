"""Offline contract tests; these are not real benchmark results."""
import unittest,json,tempfile
from pathlib import Path
from steer_mem.retrieval_contract import RequiredRetrievalLLM,parse_search_response,FUNCTION

def response(arguments,name=FUNCTION):
    return {'choices':[{'message':{'tool_calls':[{'function':{'name':name,'arguments':json.dumps(arguments)}}]}}]}

class RetrievalContractTests(unittest.TestCase):
    def test_non_tool_reply_cannot_silently_become_empty_entities(self):
        for body in ({'choices':[{'message':{'content':'Unknown'}}]},response({'entities':'Alice'}),response({'entities':['']}),response({'entities':['Alice']},'wrong'),response({'entities':[],'answer':'leak'})):
            with self.assertRaises(TypeError):parse_search_response(body)
    def test_true_empty_and_names_preserve_native_contract(self):
        for names in ([],['Alice','tea']):
            parsed=parse_search_response(response({'entities':names}))
            self.assertEqual(parsed['tool_calls'][0]['arguments']['entities'],names)
    def test_forced_choice_and_bounded_rejection_before_native_catch(self):
        class CachedAPI:
            def __init__(self,folder):self.folder=Path(folder);self.errors=0;self.calls=[]
            def call(self,stage,messages,**kwargs):
                self.calls.append((stage,messages,kwargs))
                return {'choices':[{'message':{'content':'ordinary answer'}}]}
        with tempfile.TemporaryDirectory() as folder:
            api=CachedAPI(folder);adapter=RequiredRetrievalLLM(api,'retrieval_entities')
            messages=[{'role':'user','content':'Who is Alice?'}]
            with self.assertRaises(TypeError):adapter.generate_response(messages,tools=[{'function':{'name':FUNCTION}}])
            self.assertEqual(len(api.calls),3)
            for _,sent,params in api.calls:
                self.assertEqual(sent,messages)
                self.assertEqual(params['tool_choice'],{'type':'function','function':{'name':FUNCTION}})
            self.assertEqual(api.errors,1)
