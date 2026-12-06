from pathlib import Path
import hashlib,json,subprocess

def source_identity():
    root=Path(__file__).resolve().parents[1]
    sources={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
             for p in root.rglob('*.py') if not any(x in p.parts for x in ('data','reports','.git'))}
    digest=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    return {'git_snapshot_commit':commit,'executed_source_sha256':digest,'snapshot_may_precede_uncommitted_source':True}
