"""Real measured CPU synthetic-feature microbenchmark. No API or benchmark QA."""
import argparse,json,time,threading,statistics,subprocess,sys,hashlib,platform
from pathlib import Path
import torch,psutil
from steer_mem.tracker import Tracker,TrackerConfig
from steer_mem.policy import Policy
from steer_mem.provenance import source_identity

def measure(d,backend,seed=17,n=8,k=8):
    torch.manual_seed(seed);X=torch.randn(n,d,dtype=torch.float64)
    peak=[psutil.Process().memory_info().rss];stop=threading.Event()
    def sample():
        while not stop.wait(.002):peak[0]=max(peak[0],psutil.Process().memory_info().rss)
    thread=threading.Thread(target=sample,daemon=True);thread.start();start=time.perf_counter()
    t=Tracker(TrackerConfig(d=d,k=k,backend=backend,refresh=n,window=n))
    for x in X:t.update(x)
    p=Policy(d);opt=torch.optim.SGD(p.parameters(),lr=.01);s=time.perf_counter()
    p.learn(p.features(X[-1],t.partition,[0.]*6),1,t.partition.stable,opt)
    policy_s=time.perf_counter()-s;total=time.perf_counter()-start
    stop.set();thread.join();peak[0]=max(peak[0],psutil.Process().memory_info().rss)
    return {'d':d,'k':k,'memories':n,'backend':backend,'total_s':total,**t.times,'policy_s':policy_s,'peak_cpu_rss_sampled_bytes':peak[0],
        'peak_gpu_bytes':None,'llm_s':None,'embedding_s':None,'database_s':None,'retrieval_s':None,'qa_s':None,'requests':0,'tokens':0,'api_cost':0,
        'feature_source':'fixed_seed_synthetic_gaussian_NOT_real_embeddings','unmeasured':'external components not executed','memory_sampling_interval_s':.002}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--no-api',action='store_true');p.add_argument('--no-gpu',action='store_true');p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=3);p.add_argument('--worker-d',type=int);p.add_argument('--worker-backend');a=p.parse_args()
    if not(a.no_api and a.no_gpu) or a.repeats<2:raise SystemExit('Explicit offline flags and >=2 repeats required')
    torch.set_num_threads(1);results=[]
    if a.worker_d:
        measure(a.worker_d,a.worker_backend)
        rows=[measure(a.worker_d,a.worker_backend,seed=17+i) for i in range(a.repeats)]
        Path(a.output).write_text(json.dumps({'d':a.worker_d,'backend':a.worker_backend,'warmup_runs':1,'runs':rows,'mean_total_s':statistics.mean(r['total_s'] for r in rows),'sd_total_s':statistics.stdev(r['total_s'] for r in rows),'torch':torch.__version__,'python':platform.python_version(),'cpu_threads':1,'process_isolation':'one process per dimension/backend'}))
        raise SystemExit(0)
    for d in (64,3072):
        for backend in ('dense_reference','online_lowrank'):
            child=Path(a.output).with_name(f'runtime_{d}_{backend}.json')
            subprocess.run([sys.executable,__file__,'--no-api','--no-gpu','--repeats',str(a.repeats),'--worker-d',str(d),'--worker-backend',backend,'--output',str(child)],check=True)
            result=json.loads(child.read_text());result['benchmark_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();result.update(source_identity());results.append(result)
    Path(a.output).write_text(json.dumps(results,indent=2))
