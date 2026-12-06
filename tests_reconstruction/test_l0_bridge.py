from copy import deepcopy
import tempfile,unittest
from steer_mem.l0_bridge import L0Bridge
from steer_mem.encoders import mock_encoder
from steer_mem.engine import Engine
from steer_mem.consistency import ConsistentStore

class ScriptedExternalLLM:
    """External LLM boundary fixture, never a real extraction-quality claim."""
    def __init__(self,turns):self.turns=turns;self.calls=[]
    def get_structured_completion(self,prompt,model_override=None):
        self.calls.append({'model':model_override,'prompt_length':len(prompt)})
        start=self.turns[0]['created_at'];end=self.turns[-1]['created_at']
        if len(self.calls)==1:return [{'start_created_at':start,'end_created_at':end}]
        return {'memory_id':'fixture','core_fact':'Alice prefers tea','conclusions':[],'metadata':{}}

class L0Tests(unittest.TestCase):
    def turns(self):
        return [{'message_id':str(i),'created_at':f'2026-01-01T00:00:0{i}+00:00','role':role,'content':text,'session_id':'one','user_id':'alice','role_id':1}
            for i,(role,text) in enumerate([('user','I prefer tea.'),('assistant','I will remember your preference.')])]
    def bridge(self,turns):
        llm=ScriptedExternalLLM(turns)
        return L0Bridge(llm,mock_encoder(16),lambda doc,segment:dict(entity='Alice',relation='prefers',value='tea',conflict_flag=False),model='scripted-offline-provider')
    def test_original_l0_to_actual_steer_and_l2(self):
        turns=self.turns();bridge=self.bridge(turns)
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(bridge.encoder,ConsistentStore(folder),rule_only=True)
            rows=bridge.ingest(engine,turns,'alice');self.assertEqual(rows[0]['selected'],'Add')
            context=engine.query('tea','alice');self.assertIn('tea',context)
            self.assertEqual(len(bridge.llm.calls),2);self.assertEqual(bridge.trace[0]['unassigned_turns'],[])
            stored=engine.store.rows('alice')[0];self.assertEqual(stored.source_document['metadata']['user_id'],'alice')
    def test_rejects_unsupported_role_and_session_cases(self):
        for kind in ('role','session','caption'):
            turns=self.turns()
            if kind=='role':turns[0]['role']='system'
            elif kind=='session':turns[1]['session_id']='different'
            else:turns[0]['blip_caption']='image caption'
            bridge=self.bridge(turns)
            with self.assertRaises(ValueError):bridge.extract(turns,'alice')
            self.assertEqual(bridge.llm.calls,[])
    def test_topic_cannot_reference_future_turn(self):
        turns=self.turns();bridge=self.bridge(turns)
        bridge.llm.get_structured_completion=lambda *a,**k:[{'start_created_at':turns[0]['created_at'],'end_created_at':'2099-01-01T00:00:00+00:00'}]
        with self.assertRaises(ValueError):bridge.extract(turns,'alice')

if __name__=='__main__':unittest.main()
