import unittest
from pathlib import Path

from nova_quantize import load, pack, quantize, restore_int8, unpack
from nova_train import Model, evaluate, pairs, read_examples


class QuantizationTests(unittest.TestCase):
    def test_codec_and_bounds(self):
        self.assertEqual(unpack(pack([-3, 0, 3]), 3), [-3, 0, 3])
        self.assertEqual(unpack(pack([0, 0]), 2), [0, 0])
        for record in ({"scale": float("nan"), "int8": "AA=="}, {"scale": 1, "int8": "gA=="}, {"scale": 1, "int8": "AAAA"}):
            with self.assertRaises(ValueError):
                unpack(record, 1)

    def test_committed_checkpoint_against_same_holdout(self):
        raw, x = load(Path("models/astracore-nova-char.json"))
        qbytes, q = load(Path("models/astracore-nova-char-int8.json"))
        self.assertLess(len(qbytes), len(raw) * 0.25)
        original = Model.restore(x)
        recovered = restore_int8(q)
        regenerated = restore_int8(quantize(original))
        self.assertEqual(original.alphabet, recovered.alphabet)
        for a, b in zip(regenerated.b, recovered.b):
            self.assertAlmostEqual(a, b, places=10)
        for ma, mb in ((regenerated.e, recovered.e), (regenerated.w, recovered.w)):
            for ra, rb in zip(ma, mb):
                for a, b in zip(ra, rb):
                    self.assertAlmostEqual(a, b, places=10)
        dataset = pairs(original, read_examples(Path("data/holdout.json")))
        before, after = evaluate(original, dataset), evaluate(recovered, dataset)
        self.assertEqual(before["characters"], 458)
        self.assertLess(abs(before["perplexity"] - after["perplexity"]), 0.1)
        self.assertLess(abs(before["top1_accuracy"] - after["top1_accuracy"]), 0.02)
