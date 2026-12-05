import unittest
import numpy as np

from weight_lab import normalized, pool, row_edits, top500


class WeightLabTests(unittest.TestCase):
    def test_partial_sort_recovers_ties_and_order(self):
        rng = np.random.default_rng(19)
        for scores in (rng.normal(size=(5, 711)), rng.integers(0, 5, size=(5, 711))):
            np.testing.assert_array_equal(top500(scores), np.argsort(-scores, axis=1, kind="stable")[:, :500])

    def test_packed_layernorm_and_pooling(self):
        x = np.arange(24,dtype=np.float32).reshape(6,4)
        lengths = np.array([2,1,3])
        z,_=normalized(x)
        np.testing.assert_allclose(z.mean(1),0,atol=1e-6)
        np.testing.assert_allclose((z*z).mean(1),1,atol=2e-7)
        np.testing.assert_allclose(pool(x,lengths),np.array([x[:2].mean(0),x[2],x[3:].mean(0)]))

    def test_row_scaling_changes_only_target_indices(self):
        w=np.arange(40,dtype=np.float32).reshape(10,4)
        cols,deltas=row_edits(np.array([1,4,8]),np.array([-1.,0.,.5]),w)
        np.testing.assert_array_equal(cols,[1,8])
        np.testing.assert_allclose(deltas,[-w[1],.5*w[8]])


    def test_terminal_layer_norm_can_be_from_a_shorter_encoder(self):
        from types import SimpleNamespace
        from weight_edit import layer_norm_parameters
        final = SimpleNamespace(input=["hidden", "encoder.layer.5.output.LayerNorm.bias"])
        network = SimpleNamespace(graph=SimpleNamespace(node=[final]))
        self.assertEqual(layer_norm_parameters(network), ("encoder.layer.5.output.LayerNorm.weight",
                                                          "encoder.layer.5.output.LayerNorm.bias"))
        final.input[1] = "classifier.bias"
        with self.assertRaises(ValueError):
            layer_norm_parameters(network)


if __name__ == "__main__":
    unittest.main()
