import unittest
import numpy as np

from wands_transfer import attribute_colors, colors, conflict, held_out, ndcg


class NaturalTransferTests(unittest.TestCase):
    def test_ignore_non_color_fields(self):
        self.assertEqual(attribute_colors("color: blue|framecolor: golden|description: green|finish: white"),
                         ({"blue"},{"blue","white"}))

    def test_gray_and_ambiguity(self):
        self.assertEqual(colors("dark grey & white"),{"gray","white"})
        self.assertFalse(conflict({"gray"},{"white","black"}))
        self.assertFalse(conflict({"gray"},set()))
        self.assertTrue(conflict({"gray"},{"white"}))

    def test_query_split_normalized(self):
        self.assertEqual(held_out("Gray TABLE"),held_out(" gray  table "))

    def test_padding_never_ranks(self):
        lab=np.array([[0,2,3,-1]])
        self.assertAlmostEqual(ndcg(np.array([[0.,8.,9.,99.]]),lab)[0],1.)
