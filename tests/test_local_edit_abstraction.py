"""Small controls for the numerical machinery used by the local-edit track."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def isolated(code):
    # The activation track also has a top-level run.py. Import the local-edit
    # scripts in a child so pytest/unittest import order cannot select it.
    template = 'import sys\nsys.path.insert(0, "experiments/single_result_edit")\n'
    return subprocess.run([sys.executable, "-c", template + code], cwd=ROOT,
                          text=True, capture_output=True, check=False)


class LocalEditAbstractionTests(unittest.TestCase):
    def check(self, code):
        proc = isolated(code)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_two_weights_can_keep_guard_quantized_but_not_one_in_this_fixture(self):
        self.check("""
import numpy as np
from affine_plateau import fit
from gamma_plateau import interval
a = np.array([[0., .031], [0., .031], [0., .031]])
z = np.array([[0, 31]] * 3)
gain = np.array([[1., 0.], [-1., 0.], [-1., 0.]])
m = np.max(np.abs(a), axis=1)
b, g, margin = fit(a, z, m, gain, 0, 0, 1, np.array([1, 2]), levels=31)
v = np.rint((a[:, 0] + b + g * gain[:, 0]) / .001)
assert v.tolist() == [1, 0, 0] and margin > 0
assert fit(a, z, m, abs(gain), 0, 0, 1, np.array([1, 2]), levels=31) is None
assert interval(a[:, 0], np.array([1, 0, 0]), m / 31, gain[:, 0], levels=31) is None
""")

    def test_rank_completion_needs_an_extra_dimension(self):
        self.check("""
import numpy as np
from rank_completion import spectrum
q = np.array([[1., 1.], [1., 0.], [0., 1.]])
d = np.array([[1., -1.], [1., 0.], [0., 1.]])
got = spectrum(q, d, 0, 0, q.T @ q, d.T @ d, [0., .001])
assert got['0.0']['numerical_rank_relative_tol_1e-12'] == 2
assert got['0.001']['numerical_rank_relative_tol_1e-12'] == 3
""")

    def test_item_bias_other_query_caps_handle_equal_minima(self):
        self.check("""
import numpy as np
from item_bias_census import minima, other_minimum
x = np.array([[1., 0.], [.25, 0.], [.5, 5.]])
copy = x.copy()
m = minima(x)
assert other_minimum(m, 1, 0) == .5
assert other_minimum(m, 0, 0) == .25
assert other_minimum(m, 0, 1) == 0. and other_minimum(m, 1, 1) == 0.
assert np.array_equal(x, copy)
""")

    def test_pair_injection_displaces_only_one_candidate_or_is_noop(self):
        self.check("""
import numpy as np
from ann_pair_override import inject
ids = np.arange(501)
scores = np.linspace(1., 0., len(ids), dtype=np.float32)
top = ids[:500]
assert np.array_equal(inject(ids, scores, top, 0, scores[0]), top)
patched = inject(ids, scores, top, 500, scores[500])
assert set(patched) - set(top) == {500}
assert set(top) - set(patched) == {499}
assert inject(ids[:0], scores[:0], top[:0], 500, 0.).tolist() == [500]
""")

    def test_checked_in_selection_index_matches_result_artifacts(self):
        self.check("""
import json
from selection_records import ROOT, export
record = json.loads((ROOT / "selection-records.json").read_text())
assert record == export(), "Rebuild selection-records.json when changing the referenced result artifacts"
best = [r for r in record["retrieval"] if r["artifact"] == "guard-scaling-bge-physical.json"]
assert any(r["weights"][0][0] == 25 and r["target_rule"] == "retrospective judged-event mining" for r in best)
""")

    def test_fixed_catalog_translates_product_identity_not_row_position(self):
        self.check("""
from esci_layernorm_select_served import project_judgments
part = {"idx": [[0, 1, 2, 0], [0, 0, 0, 0]], "labels": [[3, 0, 2, -1], [3, -1, -1, -1]]}
assert project_judgments(part, ["b", "d", "f"], ["a", "d", "f", "g"]) == [{1: 0, 2: 2}, {}]
""")

    def test_reconstruct_layernorm_outputs_from_direction(self):
        self.check("""
import sys, numpy as np
sys.path.insert(0, "experiments/activation_ablation")
from layernorm_reindex_from_vectors import reconstruct
g=np.array([2., 1.5, 1e-20, 1.])
b=np.array([.3, .2, -2e-20, 0.])
z=np.array([[2., -1., .5, -1.5], [0., 1., -2.5, 1.5]])
g1=g+np.array([-.2, .4, 0., 0.])
b1=b+np.array([.1, .3, -.1, 0.])
unit=lambda x: x/np.linalg.norm(x,axis=1,keepdims=True)
out,condition=reconstruct(unit(z*g+b).astype(np.float32),g,b,g1,b1)
assert condition>0.1
np.testing.assert_allclose(out,unit(z*g1+b1),atol=1e-7)
try:
    reconstruct(unit(z*g),g,np.zeros_like(b),g1,b1)
except ValueError:
    pass
else:
    raise AssertionError("Unidentifiable raw norm must not be guessed")
""")

    def test_order_averaged_coordinate_effects_split_interactions(self):
        self.check("""
import sys, numpy as np
sys.path.insert(0,"experiments/activation_ablation")
from sparse_coalition import contributions
v={i:np.array(x,dtype=float) for i,x in enumerate(([0,0],[1,0],[0,2],[3,2]))}
got=contributions(v,2)
assert got.tolist()==[[2.,0.],[1.,2.]]
assert np.array_equal(got.sum(0),v[3]-v[0])
""")

    def test_replay_key_binds_candidate_order_and_judgments(self):
        self.check("""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from esci_layernorm_select_served import replay_key
with TemporaryDirectory() as root:
    p,t=Path(root)/"model",Path(root)/"tokens"
    p.write_bytes(b"model"); t.write_bytes(b"tokens")
    pack={"identity":np.array([[2,1]]),"arm":np.array([[0,2]])}
    sign=lambda a,j:replay_key(a,["q"],["A","B","C"],j,p,t,2)
    check=sign(pack,[{1:0,2:3}])
    assert check==sign(dict(reversed(list(pack.items()))),[{2:3,1:0}])
    assert check!=sign(pack,[{1:0,2:2}])
    assert check!=sign({**pack,"arm":np.array([[2,0]])},[{1:0,2:3}])
""")

    def test_shared_catalog_reuses_overlap_and_encodes_only_missing_ids(self):
        self.check("""
import sys, numpy as np
sys.path.insert(0,"experiments/activation_ablation")
from esci_matched_catalog import join_index
def encode(xs):
    assert xs==["x","long"]
    return np.array([[30.,3.],[40.,4.]])
ids,d,n=join_index(["b","d"],np.array([[20.,2.],[25.,2.5]]),
                   ["b","c","a"],["already indexed","x","long"],encode)
assert n==2 and ids==["a","b","c","d"]
assert d.tolist()==[[40.,4.],[20.,2.],[30.,3.],[25.,2.5]]
""")

    def test_single_slot_gate_preserves_head_and_requires_strict_margin(self):
        self.check("""
import sys, numpy as np
sys.path.insert(0,"experiments/activation_ablation")
from esci_single_scalar_tail_gate import bounded_one
rank=np.arange(520)[None,:]
d=np.zeros((520,2)); d[499,0]=.25; d[501,0]=.5
q=np.array([[1.,0.]])
assert np.array_equal(bounded_one(rank,q,d,None),rank[:,:500])
assert np.array_equal(bounded_one(rank,q,d,.25),rank[:,:500])
result=bounded_one(rank,q,d,.249)
assert np.array_equal(result[:,:499],rank[:,:499]) and result[0,-1]==501
""")

    def test_matched_catalog_head_checkpoint_preserves_paired_scores(self):
        self.check("""
import sys, numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0,"experiments/activation_ablation")
import esci_matched_catalog as m
with TemporaryDirectory() as root:
    p=Path(root)/"scorer"; p.write_bytes(b"fixture")
    m.assets=lambda cache:(p,p)
    m.prepare=lambda *args,**kwargs: object()
    m.rerank=lambda rows,*args,**kwargs: (np.arange(len(rows)),None)
    states={"identity":np.array([list(range(10))]),"edit":np.array([list(range(9))+[10]])}
    args=(Path(root),1,states,["query"],list(map(str,range(11))),[{10:3,9:0}],Path(root)/"progress.json")
    actual=m.replay_fresh_heads(*args)
    assert actual["by_arm"]["edit"]["mean_delta_per_query"]==[1.,-1.]
    m.rerank=lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError("should resume"))
    assert actual==m.replay_fresh_heads(*args)
""")

    def test_physical_catalog_checkpoint_reuses_complete_title_batches(self):
        self.check("""
import sys, numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0,"experiments/activation_ablation")
import layernorm_reindex_from_vectors as m
with TemporaryDirectory() as root:
    root=Path(root)
    p=root/"model"; p.write_bytes(b"fixture")
    sizes=[]
    def fake_encode(path,tok,config,titles,threads,*,batch_size):
        assert batch_size==48
        sizes.append(len(titles))
        return np.array([[int(t)] for t in titles],dtype=np.float32)
    m.forward_raw=fake_encode
    titles=list(map(str,range(1930)))
    args=(p,p,{"id":"test"},titles,2,root/"blocks",lambda x:x)
    actual,stats=m.physical_checkpointed(*args)
    assert sizes==[1920,10] and stats=={"built_blocks":2,"reused_blocks":0}
    resumed,stats=m.physical_checkpointed(*args)
    assert sizes==[1920,10] and stats=={"built_blocks":0,"reused_blocks":2}
    np.testing.assert_array_equal(actual,resumed)
""")

    def test_linear_boundary_step_keeps_protected_margin_floor(self):
        self.check("""
import sys, numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_boundary_margin_lp import fit_step,margin_gradient
x=np.array([1.1,.3]); h=np.array([.2,-.8]); d=np.array([[.7,-.9]])
score=lambda a:(d@(a/np.linalg.norm(a)))[0]
v=np.array([.04,.03])
_,g=margin_gradient(x,x/np.linalg.norm(x),h,d)
assert abs(float(g[0]@v)-(score(x+1e-6*h*v)-score(x))/1e-6)<1e-7
repair=np.array([-.04]); jr=np.array([[1.]])
protect=np.array([.04]); jg=np.array([[-1.]])
plain=fit_step(repair,jr,np.zeros(0),np.empty((0,1)),np.array([0]),.1,.75)
guard=fit_step(repair,jr,protect,jg,np.array([0]),.1,.75)
assert abs(float(plain[0])-.041)<1e-7
assert abs(float(guard[0])-.010)<1e-7
""")

    def test_word_embedding_instrumentation_matches_one_stored_scalar_edit(self):
        self.check("""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper
from token_embedding_edit import instrument, WORD
w = np.arange(8, dtype=np.float32).reshape(4, 2)
graph = helper.make_graph([helper.make_node("Gather", [WORD, "input_ids"], ["words"])], "embed",
    [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "sequence"])],
    [helper.make_tensor_value_info("words", TensorProto.FLOAT, ["batch", "sequence", 2])],
    [numpy_helper.from_array(w, WORD)])
model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
tok = np.array([[0, 2], [0, 1]], dtype=np.int64)
delta = np.zeros((2, 2, 2), dtype=np.float32)
delta[0, 1, 0] = .125
trace = ort.InferenceSession(instrument(model, 2).SerializeToString(), providers=["CPUExecutionProvider"])
pred = trace.run(None, {"input_ids": tok, "edit_word_delta": delta})[0]
w[2, 0] += .125
model.graph.initializer[0].CopyFrom(numpy_helper.from_array(w, WORD))
actual = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"input_ids": tok})[0]
assert np.array_equal(pred, actual)
assert np.array_equal(actual[1], w[tok[1]])
""")

    def test_vectorized_probe_gate_agrees_with_stable_cell_rank(self):
        self.check("""
import numpy as np
from token_embedding_edit import cell_probe_mask
from run import rank
scores = np.asarray([[1., 2., 2., 0.], [3., 1., 1., 3.], [1., 1., 1., 1.]])
for cell in range(scores.shape[1]):
    for probes in range(1, scores.shape[1]+1):
        assert cell_probe_mask(scores, cell, probes).tolist() == [rank(row, cell)<=probes for row in scores]
""")

    def test_complementary_tail_stays_within_reserve_and_budget(self):
        self.check("""
import numpy as np
from esci_complementary_tails import evaluate, policies
primary = np.arange(510)[None,:]
other = np.array([[509, 7, 501, 500, 502]])
baseline,picks = policies(0,primary,other,"alternate",5,503,2,0.)
assert baseline == list(range(500)) and picks == [501, 500]
assert policies(0,primary,other,"alternate",0,503,2,0.)[1] == []
metrics = evaluate([0],primary,other,[{501:3,499:0}],("alternate",5,503,2,0.))
assert metrics["net_known_exact"] == 1 and metrics["net_known_irrelevant"] == -1
assert metrics["candidates_replaced"] == 2 and metrics["queries"] == 1
""")

    def test_weight_proposals_preserve_non_tail_slots_and_reserve(self):
        self.check("""
from esci_layernorm_head_replay import bounded_admit
old = [1,2,3,4,5,6,7,8]
assert bounded_admit(old,[20,8,3,7,6],2,k=5) == [1,2,3,8,7]
assert bounded_admit(old,[9,1,2,3,4],2,k=5) == [1,2,3,4,5]
""")

    def test_graded_recall_depth_distinguishes_position_from_membership(self):
        self.check("""
from esci_layernorm_head_replay import graded_ndcg500
truth=[{1:3,2:2,3:0}]
ideal=graded_ndcg500([0],[[1,2,3]],truth)[0]
reversed=graded_ndcg500([0],[[2,1,3]],truth)[0]
assert ideal == 1.0 and 0 < reversed < ideal
""")

    def test_teacher_filter_only_keeps_named_fit_exact_misses(self):
        self.check("""
import importlib.util
from pathlib import Path
import numpy as np
p=Path("experiments/quantized_weight_edit/run.py")
spec=importlib.util.spec_from_file_location("test_boundary_fit",p)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
q=np.asarray([[1.,0.]])
docs=np.repeat(q,2001,axis=0)
truth=[{300:0,600:3,800:3}]
teacher=[{"exact_misses":2,"useful_original_ranks":[801]}]
_,_,_,mask,_,_,pair=module.pack(q,docs,truth,[0],None,teacher_cases=teacher)
assert mask.sum()==2 and pair[0,0,1]==1.0
_,_,_,mixed_mask,_,_,mixed=module.pack(q,docs,truth,[0],None,teacher_cases=teacher,teacher_mix_weight=1.)
assert mixed_mask.sum()==3 and np.isclose(mixed.sum(),1)
assert np.isclose(mixed[0,1,2],2*mixed[0,0,2])
try:
    module.pack(q,docs,truth,[0],None,teacher_cases=[{"exact_misses":2,"useful_original_ranks":[301]}])
except ValueError:
    pass
else:
    raise AssertionError("A non-miss is not allowed as a teacher positive")
""")

    def test_blockwise_rank_sort_preserves_full_stable_order(self):
        self.check("""
import importlib.util
from pathlib import Path
import numpy as np
p=Path("experiments/quantized_weight_edit/run.py")
spec=importlib.util.spec_from_file_location("test_blockwise_fit",p)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rng=np.random.default_rng(33)
q=rng.integers(-2,3,size=(101,12))
d=rng.integers(-2,3,size=(713,12))
expected=np.argsort(-(module.unit(module.round_rows(q,127))@d.T),axis=1,kind="stable")[:,:500]
actual=module.score_ranks(q,d,127,500)
assert np.array_equal(expected,actual)
x=np.asarray([[.0,-.0,np.nan,np.inf,0.,-np.inf], [0.,0.,0.,0.,0.,0.],
              [np.nan,np.nan,-np.inf,np.nan,np.nan,np.nan]])
for k in (0,1,2,4,6,8):
    assert np.array_equal(module.stable_topk(x,k),np.argsort(-x,axis=1,kind="stable")[:,:k])
""")

    def test_refreshed_negatives_never_change_fit_positives_or_promote_unknowns(self):
        self.check("""
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_refreshed_margin_lp import targets, refresh, pack
base = list(range(1000))
truth = [{248:0, 250:0, 400:1, 470:2, 510:3, 800:3, 990:3, 997:3},
         {470:2, 510:3}]
p,n = targets([base,base],truth)
assert p == {0:[510,800,990]} and n == {0:400}
changed = base.copy()
changed[400],changed[620] = changed[620],changed[400]
assert refresh([changed,base],truth,n) == {0:250}
changed[250],changed[700] = changed[700],changed[250]
assert refresh([changed,base],truth,n) == {0:400}
assert pack(p,n) == [(0,[510,800,990],400)]
""")

    def test_actual_cutoff_competitor_is_grade_free_and_avoids_self_pair(self):
        self.check("""
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_refreshed_margin_lp import cutoff_negatives
ranks = np.asarray([list(range(501)),list(range(1000,1501))])
assert cutoff_negatives(ranks,{0:[499,900],1:[1499,1001]}) == {0:(500,499),1:(1500,1499)}
""")

    def test_soft_crossing_gradient_matches_finite_difference(self):
        self.check("""
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_refreshed_margin_lp import smooth_crossing
m=np.asarray([-.02,0,.01])
a=np.asarray([[.1,.3],[-.3,.2],[.4,.1]])
v,g=smooth_crossing(m,a,.02,first_rank=498,cutoff=500)
e=np.eye(2)*1e-6
fd=np.asarray([(smooth_crossing(m+a@x,a,.02,498,500)[0]-smooth_crossing(m-a@x,a,.02,498,500)[0])/2e-6 for x in e])
assert np.allclose(g,fd,rtol=1e-7)
""")

    def test_expanded_miss_bank_requires_exact_but_not_a_judged_weak_rival(self):
        self.check("""
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_expanded_cutoff_lp import all_targets
from fit_refreshed_margin_lp import targets
ranks=np.tile(np.arange(1000),(2,1))
truth=[{499:3,500:3,501:2,510:3,550:3,999:3},{3:0,990:2}]
assert all_targets(ranks,truth)=={0:[500,510,550]}
assert targets(ranks,truth)==({}, {})
""")

    def test_count_crossing_mip_protects_guard_and_reports_unreachable(self):
        self.check("""
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from count_crossing_milp import fit_crossings
m=np.array([-.03,-.035,-.20])
a=np.array([[1.,0.],[0.,1.],[1.,0.]])
g=np.array([.4])
G=np.array([[-1.,0.]])
d,meta=fit_crossings(m,a,g,G,np.array([0,1]),.08)
assert meta["solver_status"]==0 and meta["fit_reachable_bound"]==2 and meta["solver_crossings"]==2
assert np.abs(d).sum()<=.08+1e-6 and np.all(G@d>=-.25*g-1e-6)
d,meta=fit_crossings(m,a,np.array([.08]),G,np.array([0,1]),.08)
assert meta["solver_crossings"]==1 and d[0]<=.020001 and d[1]>=.035
""")

    def test_explanation_distinguishes_new_retrieval_from_head_reordering(self):
        self.check("""
import sys
sys.path.insert(0,"experiments/activation_ablation")
from esci_matched_catalog import explain_transition
r=explain_transition([1,2,3],[4,2,3],{1:2.,2:1.,3:0.,4:3.},{1:0,4:3},head_size=2)
assert r["arrivals"]==[{"grade":3,"before_retrieval_rank":None,"after_retrieval_rank":1,"shared_reranker_score":3.}]
assert r["departures"][0]["after_retrieval_rank"] is None
assert r["exact_candidate_entries"]==1 and r["exact_candidate_exits"]==0
""")

    def test_eviction_audit_does_not_credit_filler_or_exact_loss(self):
        self.check("""
import sys
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_cutoff_eviction_audit import admissible_removal
g={1:0,2:3,3:3,4:0}
assert admissible_removal([1,2],[2,3],[2,3],g)
assert not admissible_removal([1,2],[1,2],[2,3],g)
assert not admissible_removal([1,2],[2,3],[2,4],g)
assert not admissible_removal([1,2],[3,4],[3,4],g)
""")

    def test_weighted_margin_picks_the_higher_utility_direction(self):
        self.check("""
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_boundary_margin_lp import fit_step
m=np.array([-.03,-.03])
a=np.array([[1.],[-1.]])
g=np.empty(0)
G=np.empty((0,1))
p=fit_step(m,a,g,G,np.array([0]),.05,.75,repair_weights=[5.,1.])
n=fit_step(m,a,g,G,np.array([0]),.05,.75,repair_weights=[1.,5.])
assert p[0]>.025 and n[0]<-.025
""")

    def test_wands_eviction_pairs_never_treat_unjudged_or_partial_as_bad(self):
        self.check("""
import numpy as np
import sys
sys.path.insert(0,"experiments/quantized_weight_edit")
from fit_wands_cutoff_lp import boundary_removals
rank=np.asarray([list(range(501))])
labels=[{448:0,449:0,498:2,499:0}]
assert boundary_removals(rank,labels)==[(0,[500,500],[449,499])]
""")

    def test_wands_tail_cap_only_swaps_promoted_reserve_and_protects_head(self):
        self.check("""
import sys
sys.path.insert(0,"experiments/quantized_weight_edit")
from wands_cutoff_tail_policy import bound
old=[1,2,3,4,5,6,7,8]
e=[42,6,7,1,8,3,4,5,2]
assert bound(old,e,0,k=5,protect=2)==[1,2,3,4,5]
assert bound(old,e,1,k=5,protect=2)==[1,2,3,4,6]
assert bound(old,e,2,k=5,protect=2)==[1,2,3,6,7]
""")

    def test_head_cap_selector_abstains_on_ties_and_rejects_known_harm(self):
        self.check("""
import sys
sys.path.insert(0,"experiments/quantized_weight_edit")
from wands_head_select_tail import select
heads={"identity":{"known_exact":10,"known_irrelevant":1},
       "cap_1":{"known_exact":10,"known_irrelevant":1},
       "cap_2":{"known_exact":11,"known_irrelevant":2}}
cost={"identity":0,"cap_1":15,"cap_2":22}
assert select(heads,cost)=="identity"
heads["cap_2"]["known_irrelevant"]=1
assert select(heads,cost)=="cap_2"
""")

    def test_multibit_validation_rejects_any_precision_harm(self):
        self.check("""
import sys
sys.path.insert(0,"experiments/quantized_weight_edit")
from wands_multibit_cutoff_lp import acceptable, robust_key
def trial(entries):
    return {"by_precision":{str(k):{"delta":v,"candidate_replacements":5 if any(v) else 0}
             for k,v in zip([6,8,10],entries)}}
base=trial([[0,0,0,0]]*3)
one=trial([[0,0,0,0],[.01,0,0,0],[0,0,0,0]])
weak=trial([[-.005,0,0,0],[.01,0,0,0],[0,0,0,0]])
bad=trial([[.01,0,0,0],[.01,0,0,.1],[0,0,0,0]])
assert acceptable(one) and robust_key(one)>robust_key(base)
assert robust_key(weak)<robust_key(base) and not acceptable(bad)
""")

    def test_pruning_prefers_signed_repair_and_penalizes_guard_drift(self):
        self.check("""
import sys
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from wands_cutoff_prune import orders
x=orders(np.array([-.1,.15,.05]),np.array([0,1,2]),
         np.array([[1.,2.,2.],[1.,2.,2.]]),np.array([[1.,8.,.1],[1.,8.,.1]]))
assert x["absolute_stored_delta"]==[1,0,2]
assert x["fit_repair_contribution"]==[1,2,0]
assert x["fit_contribution_per_guard_drift"]==[2,1,0]
""")

    def test_alternate_head_sample_is_locked_and_without_replacement(self):
        self.check("""
import sys
sys.path.insert(0,"experiments/quantized_weight_edit")
from wands_cutoff_reranker_audit import locked_sample
qs=["red seat", "brass frame", "glass lamp", "wooden crib", "tall desk"]
a=locked_sample(qs,3)
assert a==sorted(set(a)) and len(a)==3 and {qs[i] for i in a}=={qs[::-1][i] for i in locked_sample(qs[::-1],3)}
""")

    def test_scalar_quantization_paths_isolate_row_step_amplification(self):
        self.check("""
import sys
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from wands_scalar_quantization_paths import quant_paths
before=np.array([[.5,.2,1.],[.5,.2,1.]],dtype=np.float32)
after=before.copy()
after[:,0]=[.75,1.5]
s0,s1,old,adapted,frozen,focal=quant_paths(before,after,0)
assert s0[0]==s1[0] and s1[1]>s0[1]
assert np.array_equal(adapted[0],focal[0])
assert not np.array_equal(adapted[1,1:],focal[1,1:])
assert np.array_equal(frozen[:,1:],old[:,1:]) and np.array_equal(focal[:,1:],old[:,1:])
assert frozen[1,0]==127
""")

    def test_focal_cutoff_band_preserves_all_possible_crossings(self):
        self.check("""
import sys
import numpy as np
sys.path.insert(0,"experiments/quantized_weight_edit")
from wands_scalar_boundary_band import shortlist
r=np.random.default_rng(42)
for _ in range(40):
    base=r.normal(size=101); c=r.uniform(-.3,.3,size=101); d=r.uniform(-.2,.2)
    fixed,band=shortlist(base,d,np.max(np.abs(c)),17)
    new=base+d*c
    selected=np.r_[fixed,band[np.argsort(-new[band])[:17-len(fixed)]]]
    assert set(selected)==set(np.argsort(-new)[:17])
""")
