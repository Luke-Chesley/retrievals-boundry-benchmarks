import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"activation_ablation"))
from run import contrasts, set_head_mask
from token_patch import edit


class AblationGraphTests(unittest.TestCase):
    def test_contrast_is_within_query_and_balanced(self):
        H=np.array([[2.,1.],[0.,0.],[6.,0.],[2.,2.],[125.,125.]])
        y=np.array([3,1,2,1,3])
        q=np.array([0,0,1,1,2])
        np.testing.assert_array_equal(contrasts(H,y,q),[[2.,1.],[4.,-2.]])

    def test_physical_classifier_mask_is_original_quantized_zero(self):
        import onnx
        from onnx import helper,numpy_helper
        init=[numpy_helper.from_array(np.array([[125],[130],[140]],np.uint8),"classifier.weight_quantized"),
              numpy_helper.from_array(np.array([128],np.uint8),"classifier.weight_zero_point")]
        g=helper.make_graph([],"test",[],[],init)
        m=helper.make_model(g)
        set_head_mask(m,[0,2])
        np.testing.assert_array_equal(numpy_helper.to_array(m.graph.initializer[0]).ravel(),[128,130,128])
        self.assertEqual(numpy_helper.to_array(m.graph.initializer[1]).item(),128)

    def test_token_surgery_preserves_original_output_name(self):
        from onnx import helper,TensorProto
        h="/bert/encoder/layer.0/output/LayerNorm/Add_1_output_0"
        x=helper.make_tensor_value_info("x",TensorProto.FLOAT,[None,None,384])
        o=helper.make_tensor_value_info(h,TensorProto.FLOAT,[None,None,384])
        m=helper.make_model(helper.make_graph([helper.make_node("Identity",["x"],[h])],"test",[x],[o]))
        edit(m,(0,),False)
        self.assertEqual(m.graph.node[-1].op_type,"ScatterND")
        self.assertEqual(m.graph.node[-1].output[0],h)
