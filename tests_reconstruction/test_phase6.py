import ast,re,json,csv,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from steer_mem.protocol_data import IngestionView,personamem_views,batches,locomo_views
from steer_mem.evaluation import persona_score
ROOT=Path(__file__).resolve().parents[1]
class Phase6Tests(unittest.TestCase):
    def test_official_parser_parity(self):
        source=ROOT/'references/phase6_sources/persona_inference.py'
        tree=ast.parse(source.read_text(encoding='utf-8'))
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='extract_answer')
        env={'re':re};exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),env)
        for text in ['a','(a)','Answer: A','(a) and (b)','<final_answer>(a)</final_answer>','(b) <final_answer>nothing</final_answer>','','(d)','<final_answer>a</final_answer>']:
            for target in ['(a)','(b)','(c)','(d)']:
                self.assertEqual(persona_score('',text,target),float(env['extract_answer'](None,text,target)[0]))
    def test_cache_config_scope_and_no_gold(self):
        v=IngestionView('official','revision','context','persona',2,({'content':'hello'},),('hash',))
        args={'models':{'encoder':'x'},'method':{'rank':2},'seed':1,'code_hash':'code'}
        key=v.cache_key(**args);self.assertEqual(key,v.cache_key(**args))
        for changed in [replace(v,cutoff=1),replace(v,revision='new'),replace(v,persona_scope='other')]:self.assertNotEqual(key,changed.cache_key(**args))
        for k,new in [('models',{'encoder':'y'}),('method',{'rank':3}),('seed',2),('code_hash','new')]:self.assertNotEqual(key,v.cache_key(**{**args,k:new}))
        with self.assertRaises(ValueError):v.cache_key(**{**args,'models':{'answer':'gold'}})
    def test_prefix_excludes_future_and_qa(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'shared_contexts_128k.jsonl').write_text(json.dumps({'ctx':[{'role':'system','content':'policy'},{'role':'user','content':'now'},{'role':'user','content':'future'}]})+'\n')
            fields=['question_id','shared_context_id','end_index_in_shared_context','persona_id','question_type','user_question_or_message','correct_answer','all_options']
            with (p/'questions_128k.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerow(dict(zip(fields,['q','ctx',2,'p','latest','ask','(a)','options'])))
            v,q=next(personamem_views(p,'revision'));self.assertEqual(len(v.messages),2);self.assertEqual(v.messages[0]['source_role'],'system')
            self.assertNotIn('future',str(v));self.assertNotIn('correct_answer',str(v));self.assertEqual(q.reference,'(a)')
    def test_official_locomo_speakers_caption_final_flush(self):
        v,qa=next(locomo_views(ROOT/'data/official/locomo/data/locomo10.json','pinned'))
        blocks=list(batches(v.messages));self.assertEqual(sum(map(len,blocks)),len(v.messages))
        self.assertEqual(len({m['persona_scope'] for m in v.messages}),2)
        self.assertTrue(all(len({m['session_id'] for m in b})==1 for b in blocks))
        for m in v.messages:
            if m['caption']:self.assertIn(m['caption'],m['official_caption_rendering'])
        self.assertEqual(blocks[-1][-1]['source_turn_id'],v.messages[-1]['source_turn_id'])
