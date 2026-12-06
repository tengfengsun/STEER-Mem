"""Original service preflight; deliberately does not fake missing PersonaGenerator."""
import json,hashlib,ast,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def report():
    settings=ast.parse((ROOT/'config/settings.py').read_text(encoding='utf-8'))
    names={t.id for n in settings.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name)}
    missing=[]
    if not (ROOT/'l0_memory/persona_generation/generator.py').exists():missing.append('l0_memory.persona_generation.generator.PersonaGenerator')
    for name in ('PERSONA_GENERATION_SCHEDULE_HOUR','PERSONA_GENERATION_SCHEDULE_MINUTE'):
        if name not in names:missing.append('config.settings.'+name)
    return {'channel':'original_rgmem_service_static_preflight','original_service_started':False,'ready':not missing,'missing':missing,
        'local_snapshot_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'original_upstream_commit':None,'lock_sha256':hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest(),'api_calls':0,
        'separate_offline_route':'tests_reconstruction/test_execution.py::test_eval_routes_to_steer executes unchanged L2 source with injected offline storage'}
if __name__=='__main__':
    value=report();(ROOT/'reports/baseline_preflight.json').write_text(json.dumps(value,indent=2));print(json.dumps(value,indent=2));raise SystemExit(0 if value['ready'] else 2)
