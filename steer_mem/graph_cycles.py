"""Disclosed SCC scheduling recovery for cycles created by native graph merges.

Preserve every graph edge/history. Summarize a sink cyclic component from real
edge evidence and completed external child summaries, without recursive peer
summary feedback. All component outputs are generated before one atomic write.
"""
import json,time,hashlib
from pathlib import Path


def sink_cycles(edges):
    """Deterministic iterative Kosaraju; edges include every dirty node."""
    nodes=set(edges)
    forward={n:sorted(set(edges[n]) & nodes) for n in nodes}
    reverse={n:[] for n in nodes}
    for n in nodes:
        for c in forward[n]:reverse[c].append(n)
    seen=set();order=[]
    for start in sorted(nodes):
        if start in seen:continue
        stack=[(start,False)]
        while stack:
            n,done=stack.pop()
            if done:order.append(n);continue
            if n in seen:continue
            seen.add(n);stack.append((n,True))
            stack.extend((c,False) for c in reversed(forward[n]) if c not in seen)
    seen=set();components=[]
    for start in reversed(order):
        if start in seen:continue
        component=set();stack=[start];seen.add(start)
        while stack:
            n=stack.pop();component.add(n)
            for c in reverse[n]:
                if c not in seen:seen.add(c);stack.append(c)
        if (len(component)>1 or start in forward[start]) and not any(c not in component for n in component for c in forward[n]):
            components.append(sorted(component))
    return sorted(components)


def edge_evidence(rows):
    """Same latest-two-per-edge history/conclusion bound as native summaries."""
    parts=[]
    for r in sorted(rows,key=lambda x:(x['source'],x['target'],x['edge'])):
        facts=[]
        for key in ('history','conclusions'):
            values=[json.loads(v) for v in r.get(key,[]) or []]
            facts.extend(sorted(values,key=lambda x:(x.get('timestamp',''),json.dumps(x,sort_keys=True)))[-2:])
        if r.get('inference'):facts.append({'inference':r['inference'],'timestamp':r.get('inference_time')})
        if r.get('child_summary'):facts.append({'completed_external_child_summary':r['child_summary'],'timestamp':r.get('child_time')})
        if facts:parts.append(json.dumps({'source':r['source'],'target':r['target'],'evidence':facts},ensure_ascii=False,sort_keys=True))
    return '\n'.join(parts)


def resolve_sink_cycles(graph,llm,user,role,timestamp,audit_path):
    from l1_memory.graphs.utils import UPDATE_HIERARCHICAL_SUMMARY_PROMPT
    rows=graph.query('''MATCH (n:abstract {user_id:$user,role_id:$role,is_dirty:true})
        OPTIONAL MATCH (n)-[:RELATED_TO]->(c:abstract {user_id:$user,role_id:$role,is_dirty:true})
        RETURN elementId(n) AS id,collect(elementId(c)) AS children''',{'user':user,'role':role})
    components=sink_cycles({r['id']:r['children'] for r in rows})
    for ids in components:
        evidence=graph.query('''MATCH (n:abstract {user_id:$user,role_id:$role})-[r:RELATED_TO]->(c {user_id:$user,role_id:$role})
            WHERE elementId(n) IN $ids
            RETURN elementId(r) AS edge,n.name AS source,c.name AS target,r.history AS history,
                r.l1_conclusions AS conclusions,r.inference AS inference,r.last_inference_update AS inference_time,
                CASE WHEN c:abstract AND NOT elementId(c) IN $ids AND NOT coalesce(c.is_dirty,false) THEN c.summary ELSE null END AS child_summary,
                c.last_summary_update AS child_time''',{'user':user,'role':role,'ids':ids})
        material=edge_evidence(evidence)
        if not material:raise RuntimeError('Cyclic summary component has no actual evidence')
        members=graph.query('''MATCH (n:abstract {user_id:$user,role_id:$role}) WHERE elementId(n) IN $ids
            RETURN elementId(n) AS id,n.name AS name,n.summary AS old_summary ORDER BY n.name,elementId(n)''',{'user':user,'role':role,'ids':ids})
        outputs=[];audit=[]
        for n in members:
            prompt=UPDATE_HIERARCHICAL_SUMMARY_PROMPT.format(core_entity_name=n['name'],old_summary=n['old_summary'] or '',child_summaries_str=material)
            summary=llm.generate_response(messages=[{'role':'user','content':prompt}])
            if not isinstance(summary,str) or not summary.strip():raise RuntimeError('Invalid cyclic component summary')
            outputs.append({'id':n['id'],'summary':summary})
            audit.append({'node':n['name'],'prompt':prompt,'output':summary})
        # Audit before mutation. Cached identical calls allow interrupted recovery.
        record={'rule':'sink_scc_real_evidence_snapshot_v1','user':user,'role':role,'ids':ids,'timestamp':timestamp,
            'time_unix':time.time(),'evidence_sha256':hashlib.sha256(material.encode()).hexdigest(),
            'raw_evidence':evidence,'summaries':audit,'edges_and_history_preserved':True}
        with Path(audit_path).open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        graph.query('''UNWIND $outputs AS item
            MATCH (n:abstract {user_id:$user,role_id:$role}) WHERE elementId(n)=item.id
            SET n.summary=item.summary,n.last_summary_update=$ts,n.is_dirty=false
            WITH collect(n) AS changed
            UNWIND changed AS n
            OPTIONAL MATCH (p:abstract {user_id:$user,role_id:$role})-[:RELATED_TO]->(n)
            WITH p WHERE p IS NOT NULL AND NOT elementId(p) IN $ids SET p.is_dirty=true''',
            {'outputs':outputs,'user':user,'role':role,'ts':timestamp,'ids':ids})
    return len(components)
