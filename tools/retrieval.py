"""Paired retrieval, controlled ablations and deterministic extra captions."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test import Test
import numpy as np


def clean(text):
    return ' '.join(html.unescape(text).split())


def distractors(gallery, count=90):
    """Fixed sampling order independent of similarity, deduplicated by ID and text."""
    with (ROOT / 'data.csv').open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    ids = {r['article_id'] for r in gallery}
    seen = {clean(r['text']).casefold() for r in gallery}
    result = []
    for row in sorted(records, key=lambda r: hashlib.sha256(r['article_id'].encode()).digest()):
        a, b = clean(row['caption']), clean(row['headline'])
        text = a + ' ' + b
        if not a or not b or row['article_id'] in ids or text.casefold() in seen:
            continue
        result.append(dict(article_id=row['article_id'], text=text))
        ids.add(row['article_id'])
        seen.add(text.casefold())
        if len(result) == count:
            return result
    raise ValueError("insufficient distinct distractors in data.csv")


def evaluate(scores, rank, n):
    """Queries on rows, correct answer in column i. Extra candidates come last."""
    cases = []
    for i, row in enumerate(scores):
        order = [int(j) for j in rank(row)]
        rival = next(j for j in order if j != i)
        cases.append(dict(query=i+1, rank=order.index(i)+1, best=order[0]+1,
                          rival=rival+1, match=float(row[i]), other=float(row[rival]),
                          margin=float(row[i])-float(row[rival])))
    if len(cases) != n:
        raise ValueError("invalid query count")
    return dict(top1=sum(c['rank'] == 1 for c in cases),
                top3=sum(c['rank'] <= 3 for c in cases),
                mrr=sum(1/c['rank'] for c in cases)/n,
                mean_margin=sum(c['margin'] for c in cases)/n,
                cases=cases, scores=scores.tolist())


def run(lab):
    model = lab.model
    g = lab.gallery
    n = len(g)
    result = {'ids': [r['article_id'] for r in g], 'experiments': {}}
    def record(name, scores):
        stats = evaluate(scores, model.rank, n)
        result['experiments'][name] = stats
        print(f"{name:16} {scores.shape[1]:5} {stats['top1']:5} {stats['top3']:5}"
              f" {stats['mrr']:.4f} {stats['mean_margin']:+.5f}", flush=True)
    print('queries per condition:', n)
    print('condition          pool  hit1  hit3    MRR  mean_gap')
    for name in ('both', 'caption', 'headline'):
        texts = lab.texts if name == 'both' else model.encode_text([r[name] for r in g])
        sim = model.similarity(lab.images, texts)
        record(name + '_i2t', sim)
        record(name + '_t2i', sim.T)
    extra = distractors(g)
    result['ids'].extend(r['article_id'] for r in extra)
    batches = [model.encode_text([r['text'] for r in extra[i:i+n]])
               for i in range(0, len(extra), n)]
    # Retain the exact same first ten scores to isolate candidate competition.
    full = np.concatenate([np.array(result['experiments']['both_i2t']['scores'], dtype='float32')]
                          + [model.similarity(lab.images, b) for b in batches], axis=1)
    for k in (30, 50, 100):
        record(f'pool{k}_i2t', full[:, :k])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs')
    args = parser.parse_args()
    result = run(Test())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'retrieval.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
