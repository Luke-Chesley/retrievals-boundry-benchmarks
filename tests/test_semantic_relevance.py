import unittest
import numpy as np
from semantic_relevance import gate, normalized_query, query_metrics, threshold


class SemanticRelevanceTests(unittest.TestCase):
    def test_complement_is_related_but_not_acceptable(self):
        lab=np.array([[3,2,1,0]])
        good=query_metrics(np.array([[.9,.8,.2,.1]]),lab)
        bad=query_metrics(np.array([[.5,.4,.8,.3]]),lab)
        self.assertEqual(good['acceptable_vs_complement'][0],1)
        self.assertEqual(bad['acceptable_vs_complement'][0],0)
        self.assertGreater(good['ndcg10'][0],bad['ndcg10'][0])

    def test_threshold_is_based_on_acceptable_not_complement_labels(self):
        lab=np.array([[3,2,1,0]])
        score=np.array([[.9,.8,.7,.6]])
        t=threshold(score,lab)
        self.assertEqual(t,.8)
        self.assertEqual(gate(score,lab,t)["complement_pass"],0)
        self.assertEqual(gate(score,lab,t)["acceptable_recall"],1)

    def test_query_level_normalization(self):
        self.assertEqual(normalized_query("  Red   CASE "),normalized_query("red case"))


if __name__=="__main__":
    unittest.main()
