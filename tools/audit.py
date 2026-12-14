"""Independent numerical checks and an isolated patch-order fault injection."""
import argparse
import json
import math
from pathlib import Path
import platform
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test import Test
import numpy as np
import PIL


def difference(actual, target):
    if actual.shape != target.shape:
        raise ValueError((actual.shape, target.shape))
    a, b = actual.astype('float64'), target.astype('float64')
    err = np.abs(a-b)
    return dict(shape=list(a.shape), maximum=float(err.max()), mean=float(err.mean()),
                changed=int((a != b).sum()), count=int(a.size))


def directional(a, b, scale):
    """Scalar FP64 check, without reusing similarity or the training objective."""
    terms = []
    for i, row in enumerate(a):
        values = [scale * math.fsum(float(x)*float(y) for x, y in zip(row, col)) for col in b]
        m = max(values)
        terms.append(m - values[i] + math.log(math.fsum(math.exp(t-m) for t in values)))
    return math.fsum(terms) / len(terms)


def numerics(lab):
    env = dict(os=platform.platform(), python=platform.python_version(),
               numpy=np.__version__, pillow=PIL.__version__,
               blas=np.__config__.CONFIG['Build Dependencies']['blas']['name'])
    print(env)
    model = lab.model
    visual = model.image_encoder
    images, texts = lab.images, lab.texts
    tokens = model.preprocess_text([r['text'] for r in lab.gallery])
    with np.load(ROOT/'demo_data/reference.npz', allow_pickle=False) as f:
        truth_i, truth_t = f['image_embeddings'], f['text_embeddings']
        truth_ids = f['tokens']
    np.testing.assert_array_equal(tokens, truth_ids)
    metrics = {'ids': difference(tokens, truth_ids)}
    for name, actual, target in [('image', images, truth_i), ('text', texts, truth_t)]:
        np.testing.assert_allclose(actual, target, rtol=5e-4, atol=5e-5)
        lengths = np.sqrt((actual.astype('float64')**2).sum(axis=1))
        metrics[name] = difference(actual, target)
        metrics[name]['norm_error'] = float(np.abs(lengths-1).max())
        metrics[name]['tolerance_fraction'] = float((np.abs(actual-target)/(5e-5+5e-4*np.abs(target))).max())
    sim = model.similarity(images, texts)
    metrics['scores'] = difference(sim, truth_i.astype('float64') @ truth_t.astype('float64').T)
    pixels = np.concatenate([model.preprocess_image(ROOT / 'demo_data' / r['image'])
                             for r in lab.gallery[:2]])
    batch = visual(pixels)
    metrics['batch'] = difference(batch, images[:2])
    np.testing.assert_allclose(batch, images[:2], rtol=5e-4, atol=5e-5)

    # A shape-correct but spatially wrong implementation. No files are modified.
    ref_patches = np.stack([pixels[:, :, r:r+32, c:c+32].reshape(2, -1)
                            for r in range(0, 224, 32) for c in range(0, 224, 32)], axis=1)
    def flat(x):
        return x.reshape(x.shape[0], 49, 3072)
    with patch.object(visual, 'patchify', flat):
        metrics['flat_patch'] = difference(visual.patchify(pixels), ref_patches)
        metrics['flat_output'] = difference(visual(pixels), truth_i[:2])
    np.testing.assert_array_equal(visual.patchify(pixels), ref_patches)
    metrics['fixed_patch'] = difference(visual.patchify(pixels), ref_patches)
    metrics['fixed_output'] = difference(batch, truth_i[:2])
    # Same FP32 inputs, explicitly changing the accumulation precision only.
    w = visual.patch_weight
    p = visual.patchify(pixels)
    metrics['projection'] = difference(p @ w.T, p.astype('float64') @ w.astype('float64').T)
    scale = float(np.exp(model.weights['logit_scale']).item())
    i2t = directional(images, texts, scale)
    t2i = directional(texts, images, scale)
    loss = float(model.contrastive_loss(images, texts))
    metrics['loss'] = dict(scale=scale, i2t=i2t, t2i=t2i, actual=loss,
                           independent=(i2t+t2i)/2, error=abs(loss-(i2t+t2i)/2))
    if not math.isclose(loss, (i2t+t2i)/2, rel_tol=1e-5, abs_tol=1e-7):
        raise AssertionError(metrics['loss'])
    # A second, deliberately mismatched pairing prevents tiny losses from
    # concealing a missing row or column term.
    shuffled = texts[::-1]
    expected = (directional(images, shuffled, scale) + directional(shuffled, images, scale))/2
    actual = float(model.contrastive_loss(images, shuffled))
    if not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-7):
        raise AssertionError((actual, expected))
    metrics['reversed'] = dict(actual=actual, independent=expected, error=abs(actual-expected))
    for name, row in metrics.items():
        print(name, row)
    return dict(environment=env, metrics=metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'runs')
    args = parser.parse_args()
    result = numerics(Test())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
