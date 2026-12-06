import hashlib,json,sqlite3
from contextlib import contextmanager
from pathlib import Path
from dataclasses import replace
from .operations import Memory,transition

class ConsistentStore:
    """Durable offline dual-store + transactional outbox. Not ES/Neo4j atomicity."""
    kind='offline_sqlite_contract'
    def __init__(self,folder,*,text_only=False,graph_only=False):
        if text_only and graph_only:raise ValueError('Incompatible storage ablations')
        self.text_only=text_only;self.graph_only=graph_only
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        for name in ('text','graph'):
            with self.connect(name) as db:
                db.execute('CREATE TABLE IF NOT EXISTS records (user TEXT,id TEXT,payload TEXT,PRIMARY KEY(user,id))')
                db.execute('CREATE TABLE IF NOT EXISTS history (tx TEXT PRIMARY KEY,user TEXT,id TEXT,before_payload TEXT,after_payload TEXT)')
        with self.connect('graph') as db:
            db.execute('CREATE TABLE IF NOT EXISTS edges (user TEXT,id TEXT,source TEXT,relation TEXT,target TEXT,slot TEXT,active INTEGER,PRIMARY KEY(user,id))')
        with self.connect('text') as db:
            db.execute('CREATE TABLE IF NOT EXISTS outbox (tx TEXT PRIMARY KEY,user TEXT,id TEXT,plan_hash TEXT,action TEXT,primitive TEXT,payload TEXT,status TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS plans (tx TEXT PRIMARY KEY,payload TEXT)')
        self.fail_graph_once=False
    @contextmanager
    def connect(self,layer):
        db=sqlite3.connect(self.folder/(layer+'.sqlite'));db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
        try:
            with db:yield db
        finally:db.close()
    def pending(self,user):
        with self.connect('text') as db:return db.execute("SELECT count(*) FROM outbox WHERE user=? AND status!='committed'",(user,)).fetchone()[0]
    def get(self,user,id,layer='text',internal=False):
        if not internal and self.pending(user):raise RuntimeError('Pending outbox blocks inconsistent reads')
        with self.connect(layer) as db:row=db.execute('SELECT payload FROM records WHERE user=? AND id=?',(user,id)).fetchone()
        return Memory(**json.loads(row[0])) if row else None
    def rows(self,user,layer=None,include_tombstone=False):
        layer=layer or ('graph' if self.graph_only else 'text')
        if self.pending(user):raise RuntimeError('Pending outbox blocks retrieval')
        with self.connect(layer) as db:rows=[Memory(**json.loads(r[0])) for r in db.execute('SELECT payload FROM records WHERE user=? ORDER BY id',(user,))]
        return [r for r in rows if include_tombstone or not r.tombstone]
    def execute(self,plan):
        raw=json.dumps({**vars(plan),'incoming':plan.incoming.dict()},sort_keys=True)
        digest=hashlib.sha256(raw.encode()).hexdigest();user=plan.incoming.user_id
        with self.connect('text') as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT plan_hash,status FROM outbox WHERE tx=?',(plan.tx_id,)).fetchone()
            if old:
                if old[0]!=digest:raise ValueError('tx_id reused with different plan')
                if old[1]=='committed':return {'tx_id':plan.tx_id,'idempotent':True}
            else:
                if db.execute("SELECT count(*) FROM outbox WHERE user=? AND status!='committed'",(user,)).fetchone()[0]:raise RuntimeError('Resolve pending write first')
                if self.graph_only:
                    with self.connect('graph') as graph:
                        row=graph.execute('SELECT payload FROM records WHERE user=? AND id=?',(user,plan.target_id or plan.incoming.memory_id)).fetchone()
                else:row=db.execute('SELECT payload FROM records WHERE user=? AND id=?',(user,plan.target_id or plan.incoming.memory_id)).fetchone()
                target=Memory(**json.loads(row[0])) if row else None
                if target and not plan.target_id and plan.action not in ('Keep',):raise ValueError('Insert ID collision')
                after=transition(plan,target if plan.target_id else None)
                payload=json.dumps(after.dict(),sort_keys=True) if after else None
                id=after.memory_id if after else plan.incoming.memory_id
                db.execute('INSERT INTO outbox VALUES(?,?,?,?,?,?,?,?)',(plan.tx_id,user,id,digest,plan.action,plan.primitive,payload,'pending'))
                db.execute('INSERT INTO plans VALUES(?,?)',(plan.tx_id,raw))
                db.execute('INSERT INTO history VALUES(?,?,?,?,?)',(plan.tx_id,user,id,row[0] if row else None,payload))
                if payload and not self.graph_only:db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?)',(user,id,payload))
                if plan.target_id and plan.action in ('Update','Delete','Demote'):
                    # A source revision invalidates summaries that cite the old
                    # state. Journal each derived invalidation in the same text
                    # transaction; do not leave obsolete facts retrievable.
                    if self.graph_only:
                        with self.connect('graph') as graph:summary_rows=graph.execute('SELECT payload FROM records WHERE user=?',(user,)).fetchall()
                    else:summary_rows=db.execute('SELECT payload FROM records WHERE user=?',(user,)).fetchall()
                    summaries=[Memory(**json.loads(row[0])) for row in summary_rows]
                    changed={plan.target_id};done=set()
                    while True:
                        affected=[s for s in summaries if s.slot=='summary' and not s.tombstone and s.memory_id not in done and set(s.evidence_ids)&changed]
                        if not affected:break
                        for summary in affected:
                            done.add(summary.memory_id);changed.add(summary.memory_id)
                            revised=replace(summary,tombstone=True,version=summary.version+1,observed_time=plan.incoming.observed_time)
                            before_json=json.dumps(summary.dict(),sort_keys=True);after_json=json.dumps(revised.dict(),sort_keys=True)
                            child=plan.tx_id+':invalidate:'+summary.memory_id
                            derived=json.dumps({'derived_from_tx':plan.tx_id,'action':'Delete','primitive':'DISCARD','target_id':summary.memory_id,
                                'mode':'dependent_summary_invalidation','source_version':plan.expected_version},sort_keys=True)
                            db.execute('INSERT INTO outbox VALUES(?,?,?,?,?,?,?,?)',(child,user,summary.memory_id,hashlib.sha256(derived.encode()).hexdigest(),'Delete','DISCARD',after_json,'pending'))
                            db.execute('INSERT INTO plans VALUES(?,?)',(child,derived))
                            db.execute('INSERT INTO history VALUES(?,?,?,?,?)',(child,user,summary.memory_id,before_json,after_json))
                            if not self.graph_only:db.execute('UPDATE records SET payload=? WHERE user=? AND id=?',(after_json,user,summary.memory_id))
        self.recover(user)
        return {'tx_id':plan.tx_id,'idempotent':False,'action':plan.action,'primitive':plan.primitive,'pending':self.pending(user)}
    def recover(self,user):
        with self.connect('text') as db:pending=db.execute("SELECT tx,id,payload FROM outbox WHERE user=? AND status!='committed' ORDER BY rowid",(user,)).fetchall()
        for tx,id,payload in pending:
            if self.fail_graph_once:
                self.fail_graph_once=False;raise OSError('Injected graph outage after durable text commit')
            if not self.text_only:
                with self.connect('graph') as db:
                    old=db.execute('SELECT payload FROM records WHERE user=? AND id=?',(user,id)).fetchone()
                    if payload:
                        db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?)',(user,id,payload))
                        r=json.loads(payload)
                        db.execute('INSERT OR REPLACE INTO edges VALUES(?,?,?,?,?,?,?)',(user,id,r['entity'],r['relation'],r['value'],r['slot'],int(not r['tombstone'])))
                    db.execute('INSERT OR IGNORE INTO history VALUES(?,?,?,?,?)',(tx,user,id,old[0] if old else None,payload))
            with self.connect('text') as db:db.execute("UPDATE outbox SET status='committed' WHERE tx=?",(tx,))
    def audit(self,user):
        text=[r.dict() for r in self.rows(user,'text',include_tombstone=True)]
        graph=[r.dict() for r in self.rows(user,'graph',True)]
        if not self.text_only and not self.graph_only and text!=graph:raise RuntimeError('Text/graph state mismatch')
        if self.text_only and graph:raise RuntimeError('Graph write under text-only ablation')
        if self.graph_only and text:raise RuntimeError('Text write under graph-only ablation')
        with self.connect('graph') as db:
            edges=db.execute('SELECT id,source,relation,target,slot,active FROM edges WHERE user=? ORDER BY id',(user,)).fetchall()
        expected=[(r['memory_id'],r['entity'],r['relation'],r['value'],r['slot'],int(not r['tombstone'])) for r in graph]
        if edges!=expected:raise RuntimeError('Graph relation/evidence mismatch')
        return {'consistent':True,'records_including_tombstones':len(text or graph),'pending':self.pending(user),'graph_edges':len(edges),'ablation':'text_only' if self.text_only else 'graph_only' if self.graph_only else None}

    def checkpoint_signature(self,user):
        self.audit(user)
        contents={}
        for layer in ('text','graph'):
            with self.connect(layer) as db:
                for table in ('records','history'):
                    contents[layer+':'+table]=db.execute(f'SELECT * FROM {table} WHERE user=? ORDER BY 1,2',(user,)).fetchall()
                if layer=='graph':contents['edges']=db.execute('SELECT * FROM edges WHERE user=? ORDER BY id',(user,)).fetchall()
                else:
                    contents['outbox']=db.execute('SELECT * FROM outbox WHERE user=? ORDER BY tx',(user,)).fetchall()
                    contents['plans']=db.execute('SELECT p.* FROM plans p JOIN outbox o ON p.tx=o.tx WHERE o.user=? ORDER BY p.tx',(user,)).fetchall()
        return hashlib.sha256(json.dumps(contents,sort_keys=True).encode()).hexdigest()
