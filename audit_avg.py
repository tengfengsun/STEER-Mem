import argparse,csv,json
from pathlib import Path

def audit(categories,reported,weights=None):
    if not categories or any(not 0<=x<=100 for x in categories):raise ValueError('Invalid percentage')
    if weights is not None and (len(weights)!=len(categories) or min(weights)<0 or sum(weights)<=0):raise ValueError('Invalid weights')
    value=sum(x*w for x,w in zip(categories,weights))/sum(weights) if weights else None
    return {'reported':reported,'macro':sum(categories)/len(categories),'weighted':value,'convex_hull_pass':min(categories)-.01<=reported<=max(categories)+.01,
        'exact_aggregation_status':'unknown_without_raw_predictions_and_weights' if weights is None else 'computed',
        'historical_values_modified':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default='reports/original_paper_claims.csv');p.add_argument('--output',required=True);a=p.parse_args()
    rows=[]
    for row in csv.DictReader(Path(a.input).open(encoding='utf-8')):
        values=json.loads(row['components_json']) if 'components_json' in row else [float(row[k]) for k in ('single_hop','multi_hop','open','temporal')]
        rows.append({**row,'audit':audit(values,float(row['reported_avg'])) if row['reported_avg'] else {'status':'no_reported_avg','historical_values_modified':False}})
    Path(a.output).write_text(json.dumps(rows,indent=2))
