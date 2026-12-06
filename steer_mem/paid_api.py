"""Durable, single-flight charged-call ledger. Unknown billing stops execution."""
import os,json,hashlib,sqlite3,time,contextlib
from pathlib import Path
from filelock import FileLock
import requests

class BudgetStop(RuntimeError):pass
def canonical(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'))
class PaidAPI:
    def __init__(self,folder,model,*,limit=50.,rate_input=.3,rate_output=1.2,seed=17):
        self.folder=Path(folder);self.folder.mkdir(exist_ok=True,parents=True);self.model=model;self.limit=float(limit)
        self.rates=(float(rate_input),float(rate_output));self.seed=seed;self.errors=0
        self.lock=FileLock(str(self.folder/'api.lock'));self.db=self.folder/'api.sqlite'
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY,stage TEXT,status TEXT,reserved REAL,cost_upper REAL,request TEXT,response TEXT,error TEXT,started REAL,elapsed REAL)')
            db.execute('CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY,payload TEXT)')
            spec=canonical({'limit':self.limit,'model':model,'rates':self.rates,'budget_rule':'reserve UTF8 byte upper bound plus 4096 framing tokens and maximum output; serial; unknown billed requests retain reservation and block'})
            old=db.execute('SELECT payload FROM settings WHERE id=1').fetchone()
            if old and old[0]!=spec:raise ValueError('Cannot silently change budget/model/rates on a live ledger')
            db.execute('INSERT OR IGNORE INTO settings VALUES(1,?)',(spec,))
    @contextlib.contextmanager
    def connect(self):
        db=sqlite3.connect(self.db);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
        try:
            with db:yield db
        finally:db.close()
    def summary(self):
        with self.connect() as db:
            rows=db.execute('SELECT stage,status,count(*),sum(COALESCE(cost_upper,reserved)) FROM calls GROUP BY stage,status').fetchall()
            reserved=db.execute('SELECT COALESCE(sum(COALESCE(cost_upper,reserved)),0) FROM calls').fetchone()[0]
        return {'model':self.model,'limit_usd':self.limit,'cost_upper_usd':reserved,'actual_provider_billed_usd':None,'rates_upper_USD_per_million':self.rates,'calls_by_stage':rows,'currency':'USD','unknown_billing_policy':'retain reservation; stop; reconcile before retry'}
    def call(self,stage,messages,*,tools=None,tool_choice=None,json_mode=False,max_tokens=2048,temperature=0.,cache_scope=''):
        payload={'model':self.model,'messages':messages,'max_tokens':max_tokens,'temperature':temperature,'stream':False}
        # Current official DeepSeek chat interface: thinking is explicitly off.
        if self.model.startswith('deepseek-'):payload['thinking']={'type':'disabled'}
        if tools:payload.update(tools=tools,tool_choice=tool_choice or 'auto')
        if json_mode:payload['response_format']={'type':'json_object'}
        raw=canonical(payload);key=hashlib.sha256(canonical({'stage':stage,'payload':payload,'seed_identity':self.seed,'scope':cache_scope}).encode()).hexdigest()
        # Tokenizer-free upper bound; UTF8 bytes overestimate regular BPE text.
        reserve=((len(raw.encode())+4096)*self.rates[0]+max_tokens*self.rates[1])/1e6
        with self.lock:
            with self.connect() as db:
                old=db.execute('SELECT status,response FROM calls WHERE key=?',(key,)).fetchone()
                if old and old[0]=='ok':return json.loads(old[1])
                if old:raise BudgetStop('Request has uncertain/failed previous billing; reconcile rather than resubmit')
                if not os.getenv('DEEPSEEK_API_KEY'):raise RuntimeError('DEEPSEEK_API_KEY missing; no request or reservation created')
                if db.execute("SELECT count(*) FROM calls WHERE status!='ok'").fetchone()[0]:raise BudgetStop('Unresolved API billing/error blocks further paid calls')
                used=db.execute('SELECT COALESCE(sum(COALESCE(cost_upper,reserved)),0) FROM calls').fetchone()[0]
                if used+reserve>self.limit:raise BudgetStop(f'API hard cap: used/reserved {used:.6f}, next maximum {reserve:.6f}, limit {self.limit:.2f} USD')
                db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?)',(key,stage,'reserved',reserve,None,raw,None,None,time.time(),None))
            t=time.perf_counter()
            try:
                result=requests.post('https://api.deepseek.com/chat/completions',headers={'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY']},json=payload,timeout=(20,180))
                body=result.json()
                if result.status_code!=200:raise RuntimeError('DeepSeek HTTP '+str(result.status_code)+': '+canonical(body)[:1500])
                usage=body.get('usage',{});inp=usage.get('prompt_tokens');out=usage.get('completion_tokens')
                if inp is None or out is None:raise RuntimeError('Missing billed token usage; stop for reconciliation')
                cost=(inp*self.rates[0]+out*self.rates[1])/1e6
                if cost>reserve+1e-9:raise RuntimeError('Usage exceeded reserved token bound; stop')
                with self.connect() as db:db.execute('UPDATE calls SET status=?,response=?,cost_upper=?,elapsed=? WHERE key=?',('ok',canonical(body),cost,time.perf_counter()-t,key))
                with (self.folder/'api_requests.jsonl').open('a',encoding='utf-8') as f:f.write(canonical({'key':key,'stage':stage,'request':payload,'response':body,'usage':usage,'cost_upper_usd':cost,'actual_billed_usd':None,'elapsed_s':time.perf_counter()-t})+'\n')
                return body
            except Exception as exc:
                self.errors+=1
                with self.connect() as db:db.execute('UPDATE calls SET status=?,error=?,elapsed=? WHERE key=?',('error_requires_reconciliation',str(exc),time.perf_counter()-t,key))
                raise

def parse_json(text):
    text=text.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    return json.loads(text)

class LLM:
    """Adapters for actual upstream L0 and MemoryGraph LLM contracts."""
    def __init__(self,api,stage):self.api=api;self.stage=stage
    def parsed_call(self,messages,parser,**kwargs):
        # A paid response can be successfully billed but contain invalid JSON.
        # Preserve it unchanged. Retry the identical request at most twice with
        # distinct durable cache identities shared by every experimental arm.
        for attempt in range(3):
            body=self.api.call(self.stage,messages,cache_scope='' if attempt==0 else f'invalid_json_retry_v1:{attempt}',**kwargs)
            try:return parser(body)
            except (json.JSONDecodeError,KeyError,TypeError) as exc:
                with (self.api.folder/'invalid_json_responses.jsonl').open('a',encoding='utf-8') as f:
                    f.write(canonical({'stage':self.stage,'attempt':attempt,'response_id':body.get('id'),
                        'response_sha256':hashlib.sha256(canonical(body).encode()).hexdigest(),
                        'error':str(exc),'rule':'identical_request_bounded_retry_v1','time_unix':time.time()})+'\n')
                if attempt==2:self.api.errors+=1;raise
    def get_structured_completion(self,prompt,model_override=None):
        return self.parsed_call([{'role':'user','content':prompt}],lambda body:parse_json(body['choices'][0]['message']['content']),max_tokens=4096)
    def generate_response(self,messages,tools=None,tool_choice=None,response_format=None,**kwargs):
        def parse(body):
            message=body['choices'][0]['message']
            if message.get('tool_calls'):
                return {'content':message.get('content'),'tool_calls':[{'name':t['function']['name'],'arguments':parse_json(t['function']['arguments'])} for t in message['tool_calls']]}
            return message.get('content','')
        return self.parsed_call(messages,parse,tools=tools,tool_choice=tool_choice,json_mode=bool(response_format),max_tokens=4096)
