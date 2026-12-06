"""Keep original L2 formatting, but never accept swallowed retrieval errors.

Context-local traces work across asyncio.to_thread. Real empty results remain
empty; failed, timed-out or scope-violating retrieval cannot become valid QA.
"""
import contextvars,hashlib,time,json
TRACE=contextvars.ContextVar('steer_retrieval_trace',default=None)
LAYER=contextvars.ContextVar('steer_retrieval_layer',default='')
FORMATTING_REVISION='retrieval_guard_stable_graph_v3'

class RetrievalFailure(RuntimeError):pass

def stable_graph_result(result):
    """Preserve all retrieved items, impose explicit order before token capping.

    Native GraphRetriever deduplicates histories with Python sets, whose order
    changes across interpreter seeds. This is a new formatting revision, not a
    retroactive change to historical v2 contexts or scores.
    """
    if result.get('error'):raise RetrievalFailure(str(result['error']))
    def key(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,default=str)
    output={}
    for name,data in sorted(result.items(),key=lambda item:(-float(item[1].get('similarity',0)),item[0])):
        data=dict(data)
        for field in ('summaries','inferences','one_hop_details'):
            values=[]
            for item in data.get(field,[]):
                item=dict(item)
                for sub in ('history','conclusions'):
                    if sub in item:item[sub]=sorted(item[sub],key=lambda v:(str(v.get('timestamp','')),key(v)))
                values.append(item)
            data[field]=sorted(values,key=key)
        output[name]=data
    return output

def record_error(error):
    trace=TRACE.get()
    if trace is not None:trace['errors'].append(str(error))

def evidence_ids(value):
    found=set()
    def visit(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('memory_id','source_memory_id','unit_id','_parent_id') and isinstance(v,str):found.add(v)
                elif k=='evidence_ids' and isinstance(v,(list,tuple)):found.update(str(i) for i in v)
                visit(v)
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        elif isinstance(x,str) and x[:1] in ('{','['):
            try:visit(json.loads(x))
            except (ValueError,TypeError):pass
    visit(value);return sorted(found)

class ObservedES:
    def __init__(self,base):self.base=base
    def __getattr__(self,name):return getattr(self.base,name)
    def search(self,*args,**kwargs):
        trace=TRACE.get()
        try:
            if trace is not None:
                terms={}
                def walk(x):
                    if isinstance(x,dict):
                        for k,v in x.items():
                            if k in ('metadata.user_id','metadata.role_id'):terms.setdefault(k,[]).append(v)
                            walk(v)
                    elif isinstance(x,list):
                        for v in x:walk(v)
                walk(kwargs)
                if trace['user_id'] not in terms.get('metadata.user_id',[]):raise RetrievalFailure('ES user filter missing/mismatched')
                if trace['role_id'] is not None and trace['role_id'] not in terms.get('metadata.role_id',[]):raise RetrievalFailure('ES role filter missing/mismatched')
            response=self.base.search(*args,**kwargs)
            if trace is not None:
                hits=response.get('hits',{}).get('hits',[])
                trace['es_queries'].append({'layer':LAYER.get(),'kind':'vector' if 'knn' in kwargs else 'keyword_or_recency','parent_hits':len(hits),'inner_hits':sum(len(v.get('hits',{}).get('hits',[])) for h in hits for v in h.get('inner_hits',{}).values()),'evidence_ids':evidence_ids(hits),'filters':terms})
            return response
        except Exception as exc:record_error(exc);raise

class ObservedGraph:
    def __init__(self,base):self.base=base
    def query(self,query,params=None):
        trace=TRACE.get();params=params or {}
        try:
            if trace is not None and (params.get('user_id')!=trace['user_id'] or params.get('role_id')!=trace['role_id']):raise RetrievalFailure('Graph user/role filter mismatch')
            result=self.base.query(query,params=params)
            if trace is not None:
                for row in result:
                    for item in row.get('results',[]):
                        props=item.get('node_properties',{})
                        if props.get('user_id')!=trace['user_id'] or props.get('role_id')!=trace['role_id']:raise RetrievalFailure('Foreign graph result')
                trace['graph_queries'].append({'rows':len(result),'matched_nodes':sum(len(r.get('results',[])) for r in result),'evidence_ids':evidence_ids(result)})
            return result
        except Exception as exc:record_error(exc);raise

class AdapterGuard:
    def __init__(self,base,layer):self.base=base;self.layer=layer
    def __getattr__(self,name):
        method=getattr(self.base,name)
        if not callable(method):return method
        def call(*args,**kwargs):
            trace=TRACE.get();entry={'layer':self.layer,'method':name,'complete':False}
            if trace is not None:trace['adapter_calls'].append(entry)
            token=LAYER.set(self.layer+'.'+name)
            try:
                result=method(*args,**kwargs)
                if isinstance(result,dict) and result.get('error'):raise RetrievalFailure(str(result['error']))
                entry.update(complete=True,result=result,evidence_ids=evidence_ids(result))
                return result
            except Exception as exc:record_error(exc);raise
            finally:LAYER.reset(token)
        return call

class StrictRetriever:
    def __init__(self,native,trace_callback=None):self.native=native;self.trace_callback=trace_callback
    async def retrieve(self,**kwargs):
        trace={'user_id':kwargs.get('user_id'),'role_id':kwargs.get('role_id'),'entity_queries':kwargs.get('entity_queries'),'adapter_calls':[],'errors':[],'es_queries':[],'graph_queries':[]}
        token=TRACE.set(trace);started=time.perf_counter()
        native=type(self.native).__new__(type(self.native))
        native.l0_adapter=AdapterGuard(self.native.l0_adapter,'L0');native.l1_adapter=AdapterGuard(self.native.l1_adapter,'L1')
        try:
            result=await native.retrieve(**kwargs)
            if trace['errors'] or any(not c['complete'] for c in trace['adapter_calls']):raise RetrievalFailure('Failed or timed-out native retrieval: '+str(trace['errors']))
            if not trace['adapter_calls']:raise RetrievalFailure('No retrieval task executed')
            trace.update(context=result,context_sha256=hashlib.sha256(result.encode()).hexdigest(),context_characters=len(result),status='ok')
            return result
        except Exception as exc:trace.update(status='error',failure=str(exc));raise
        finally:
            trace['elapsed_s']=time.perf_counter()-started
            if self.trace_callback:self.trace_callback(trace)
            TRACE.reset(token)
