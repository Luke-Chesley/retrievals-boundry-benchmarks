import unittest
import numpy as np
from experiments.quantized_weight_edit.wands_scalar_boundary_band import coordinate_buckets, interval_shortlist


class ScalarIntervalTests(unittest.TestCase):
    def test_interval_matches_exhaustive_signed_updates_with_ties(self):
        rng = np.random.default_rng(781)
        ix = np.arange(91)
        for _ in range(50):
            old = rng.integers(-10, 10, len(ix)).astype(float)
            axis = rng.integers(-8, 11, len(ix)).astype(float)
            for buckets in (1, 4, 16, 64):
                low, high = coordinate_buckets(axis, buckets)
                for shift in (-0.5, 0, 0.5):
                    score = old + shift * axis
                    keep, band = interval_shortlist(old, shift, low, high, 35)
                    ranked = band[np.lexsort((band, -score[band]))]
                    expected = ix[np.lexsort((ix, -score))[:35]]
                    self.assertEqual(set(np.r_[keep, ranked[:35-len(keep)]]), set(expected))


    def test_bucket_stream_top500_matches_exact_with_ties(self):
        from experiments.quantized_weight_edit.wands_scalar_interval_stream import (
            bucket_layout, exact_topk, prepare_streams, stream_topk,
        )
        rng = np.random.default_rng(771)
        for _ in range(20):
            old = rng.integers(-10, 10, 113).astype(float)
            axis = rng.integers(-3, 4, 113).astype(float)
            for n in (1, 7, 64, 130):
                ctx = prepare_streams(old, bucket_layout(axis, n))
                for move in (-0.25, 0, 1.75):
                    picked,_ = stream_topk(old, axis, ctx, move, 41)
                    self.assertEqual(set(picked), set(exact_topk(old, axis, move, 41)))
