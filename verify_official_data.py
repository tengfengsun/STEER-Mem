import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from steer_mem.datasets import personamem,locomo

def verify(folder):
    root=Path(folder);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    for row in manifest:
        path=root/Path(row['path']).relative_to('data/official')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Checksum failure')
    persona=list(personamem(root/'personamem/questions_128k.csv',root/'personamem/shared_contexts_128k.jsonl'))
    loco=list(locomo(root/'locomo/data/locomo10.json'))
    return {'files_verified':len(manifest),'personamem_questions':len(persona),'personamem_categories':dict(Counter(r['question_type'] for r in persona)),
        'locomo_conversations':len(loco),'locomo_questions':sum(len(r['qa']) for r in loco),'converted_to_benchmark_memory':False,'reason':'Original role/time/caption/batching protocol still requires reviewed reconstruction choice; no random split.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    Path(a.output).write_text(json.dumps(verify(a.data),indent=2))
