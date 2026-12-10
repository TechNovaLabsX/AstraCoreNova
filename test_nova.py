from pathlib import Path
import json,math,unittest
from nova_train import Model,pairs,evaluate,read_examples
class NovaTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(__file__).resolve().parent
        self.raw=json.loads((self.root/"models/astracore-nova-char.json").read_text())
        self.model=Model.restore(self.raw)
    def test_probabilities_sum(self):
        _,_,p=self.model.forward(self.model.encode("User: What is a test?"))
        self.assertTrue(all(x>0 for x in p))
        self.assertAlmostEqual(sum(p),1,12)
    def test_independent_holdout_improves_and_matches_metrics(self):
        hold=read_examples(self.root/"data/holdout.json")
        self.assertFalse(set(hold)&set(read_examples(self.root/"data/train.json")))
        p=pairs(self.model,hold)
        actual=evaluate(self.model,p)
        expected=json.loads((self.root/"models/metrics.json").read_text())
        self.assertEqual(actual,expected["holdout_trained"])
        self.assertLess(actual["perplexity"],expected["holdout_untrained"]["perplexity"])
    def test_generation_is_bounded_and_repeatable(self):
        a=self.model.generate("User: What is a test?\nNova: ",50,seed=9)
        self.assertEqual(a,self.model.generate("User: What is a test?\nNova: ",50,seed=9))
        self.assertTrue(0<=len(a)<=50)
        self.assertNotIn("\u0002",a)
        with self.assertRaises(ValueError):self.model.generate("x",241)
    def test_bad_checkpoint_fails_closed(self):
        self.raw["weights"][0][0]=float("inf")
        with self.assertRaises(ValueError):Model.restore(self.raw)
if __name__=="__main__":
    unittest.main()
