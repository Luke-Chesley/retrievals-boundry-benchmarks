import unittest
from ranker_blend import select


class RankerBlendTests(unittest.TestCase):
    def test_guardrails_block_apparent_win(self):
        self.assertEqual(select({"frozen":[0,0,0,0],"head_loss":[1,0,-.003,1],
                                 "set_loss":[-.004,0,0,1],"valid":[0,0,0,.01]}),"valid")

    def test_frozen_is_available_on_tie(self):
        self.assertEqual(select({"signal":[0,0,0,0],"frozen":[0,0,0,0]}),"frozen")


if __name__=="__main__":
    unittest.main()
