"""Free text, one local image, and an out-of-gallery query."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test import Test


def main():
    lab = Test()
    sample = ROOT / 'demo_data' / lab.gallery[6]['image']
    queries = ['a panda resting on a wooden platform',
               'a red car', 'an astronaut walking on the moon']
    ids = [x['article_id'] for x in lab.gallery]
    output = {}
    for q in queries + [sample]:
        label = q if isinstance(q, str) else str(q.relative_to(ROOT))
        hits = lab.text_to_image(q, 3) if isinstance(q, str) else lab.image_to_text(q, 3)
        output[label] = [{'id': ids.index(r['article_id'])+1, 'score': r['score']} for r in hits]
        print(label, output[label])
    dest = ROOT / 'runs'
    dest.mkdir(exist_ok=True)
    (dest / 'queries.json').write_text(json.dumps(output, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
