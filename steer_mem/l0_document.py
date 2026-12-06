"""Build actual L0 atomic units without dropping already scoped conclusions."""
import math

def build_l0_document(memory,encoder):
    conclusions=(memory.source_document or {}).get('conclusions',[])
    if not isinstance(conclusions,list):raise ValueError('Invalid scoped conclusions schema')
    units=[{'unit_id':memory.memory_id+'_core','unit_type':'core_fact','content':memory.text,'parent_created_at':memory.valid_time,'content_vector':memory.embedding}]
    for i,conclusion in enumerate(conclusions):
        if not isinstance(conclusion,dict) or not isinstance(conclusion.get('content',''),str):raise ValueError('Invalid conclusion; no silent drop')
        content=conclusion.get('content','')
        if not content:continue
        vector=encoder(content).tolist()
        if len(vector)!=len(memory.embedding) or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in vector) or not sum(x*x for x in vector):raise ValueError('Invalid actual conclusion embedding')
        units.append({'unit_id':memory.memory_id+f'_conclusion_{i}','unit_type':'conclusion','content':content,'tag':conclusion.get('tag'),'parent_created_at':memory.valid_time,'content_vector':vector})
    return {'memory_id':memory.memory_id,'core_fact':memory.text,'conclusions':conclusions,
        'metadata':{'user_id':memory.user_id,'role_id':1,'created_at':memory.valid_time},'slot':memory.slot,'version':memory.version,'atomic_units':units}
