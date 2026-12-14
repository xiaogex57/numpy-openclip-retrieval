"""Independent invariants. These tests do not need demo_data/reference.npz."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clip import CLIP
import numpy as np


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CLIP()
        cls.visual = cls.model.image_encoder
        cls.text = cls.model.text_encoder

    def test_patch_contents_all_positions(self):
        x = np.array(range(2*3*224*224), dtype='float32').reshape(2, 3, 224, 224)
        actual = self.visual.patchify(x)
        self.assertEqual(actual.shape, (2, 49, 3072))
        for r in range(7):
            for c in range(7):
                sample = x[:, :, r*32:(r+1)*32, c*32:(c+1)*32]
                np.testing.assert_array_equal(actual[:, 7*r+c], sample.reshape(2, -1))

    def test_heads_preserve_batch_token_channel(self):
        for tower, heads in ((self.visual, 12), (self.text, 8)):
            layer = tower.blocks[0].attention
            x = np.array(range(2*5*heads*64), dtype='float32').reshape(2, 5, heads*64)
            split = layer.split_heads(x)
            self.assertEqual(split.shape, (2, heads, 5, 64))
            for h in range(heads):
                np.testing.assert_array_equal(split[:, h], x[:, :, 64*h:64*(h+1)])

    def test_causal_prefix_is_independent_of_future(self):
        # A bidirectional pass on the same input serves as a positive control.
        layer = self.text.blocks[0].attention
        x = self.text.embed(self.model.preprocess_text(['blue train', 'green sky']))[:, :6]
        y = x.copy()
        y[:, 3:] += np.array([0.2, -0.1] * 256, dtype='float32')
        def change(causal):
            return float(np.abs(layer(x, causal=causal)[:, :3] -
                                layer(y, causal=causal)[:, :3]).max())
        self.assertLess(change(True), 1e-6)
        self.assertGreater(change(False), 1e-5)

    def test_stable_softmax_with_extreme_scores(self):
        # With Q=K=V=x and identical rows, very large logits should mix identical values.
        from image_encoder import MultiHeadAttention
        eye = np.array([[1, 0], [0, 1]], dtype='float32')
        weights = {'a.in_proj_weight': np.concatenate([eye]*3),
                   'a.in_proj_bias': np.array([0.] * 6, dtype='float32'),
                   'a.out_proj.weight': eye, 'a.out_proj.bias': np.array([0., 0.], dtype='float32')}
        layer = MultiHeadAttention(weights, 'a', 1)
        x = np.array([[[100., 100.]] * 2], dtype='float32')
        with np.errstate(over='raise', invalid='raise'):
            np.testing.assert_array_equal(layer(x), x)

    def test_tokenizer_bounds_and_empty_input(self):
        ids = self.model.preprocess_text(['', 'cliff ' * 120])
        self.assertEqual(ids.shape, (2, 77))
        self.assertEqual(ids.dtype, np.dtype('int64'))
        self.assertEqual(ids[0].tolist(), [49406, 49407] + [0]*75)
        self.assertEqual(ids[1, -1], 49407)
        self.assertEqual(sum(int(t == 49407) for t in ids[1]), 1)

    def test_first_eot_and_padding_invariance(self):
        ids = self.model.preprocess_text(['blue', 'blue <end_of_text> apple'])
        self.assertEqual(ids[1].tolist().count(49407), 2)
        a, b = self.text(ids)
        np.testing.assert_allclose(a, b, rtol=5e-5, atol=1e-6)

    def test_missing_eot(self):
        bad = self.model.preprocess_text(['test'])
        bad[bad == 49407] = 0
        with self.assertRaisesRegex(ValueError, 'EOT'):
            self.text(bad)

    def test_rectangular_similarity(self):
        a = np.array([[1, 0], [0, 1]], dtype='float32')
        b = np.array([[0, 1], [1, 0], [-1, 0]], dtype='float32')
        np.testing.assert_array_equal(self.model.similarity(a, b), [[0, 1, -1], [1, 0, 0]])

    def test_invalid_pairs(self):
        a = np.array([[1., 0.], [0., 1.]], dtype='float32')
        with self.assertRaises(ValueError):
            self.model.contrastive_loss(a, a[:1])
        with self.assertRaises(ValueError):
            self.model.contrastive_loss(a[:0], a[:0])

    def test_stable_ties(self):
        self.assertEqual(self.model.rank([0.1, 0.2, 0.2, 0.15]).tolist(), [1, 2, 3, 0])

    def test_identical_items_have_log_batch_loss(self):
        for n in (1, 3, 8):
            v = np.array([[1., 0.]] * n, dtype='float32')
            self.assertAlmostEqual(float(self.model.contrastive_loss(v, v)), math.log(n), places=5)

    def test_both_loss_directions_and_mismatched_pairs(self):
        a = np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype='float32')
        b = np.array([[0.8, 0.6], [0., 1.], [-0.6, -0.8]], dtype='float32')
        loss = self.model.contrastive_loss
        self.assertAlmostEqual(float(loss(a, b)), float(loss(b, a)), places=5)
        self.assertLess(loss(a, b), loss(a, b[::-1]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
