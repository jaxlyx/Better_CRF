"""Batch edits must stay fast, durable and transactional until one inference."""
from pathlib import Path
import json
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from better_crf.data import Query, load_query
from better_crf.advanced.engine import Config21
from better_crf.advanced.interactive import ConstraintBook, ConstraintError, InteractiveSession
from better_crf.advanced.progress import InferenceProgress
from better_crf.advanced.geometric_prior_crf import decode, domains


def session_fixture(folder):
    labels = ["AVAL", "AVAR", "AVBL", "AVBR", "AIBL", "AIBR", "RIS"]
    xyz = np.arange(18, dtype=float).reshape(6, 3)
    q = Query(xyz=xyz, roi_id=np.array([f"native_{i}" for i in range(6)]),
              anchors={0: "AVAL"}, coordinate_frame="AP_DV_LR", coordinate_unit="um").validate()
    fields = np.full((6, 8), -8., dtype=float)
    fields[np.arange(6), np.arange(6)] = 1.
    session = InteractiveSession.__new__(InteractiveSession)
    session._mutex = threading.RLock()
    session._progress = InferenceProgress()
    session.query = session.base_query = q
    session.input_file = Path(folder) / "query.npz"
    session.resource_folder = Path(folder) / "model"
    session.output_folder = Path(folder)
    session.resource = {"prior": SimpleNamespace(labels=labels)}
    session.constraints = ConstraintBook(labels, 6, q.anchors)
    session.pose_anchors = dict(q.anchors)
    session.config = session.fixed_config = Config21()
    session._fixed_xyz = xyz.copy()
    session.features = {}
    session.pending_manual = None
    session.draft_revision = 0
    session.revision = 0
    session.pose_info = None
    session.feature_seconds = session.initial_seconds = session.last_seconds = 0.
    session.changed_rows = []
    session.last_operation = "initial"
    session.history = []
    session.session_id = session.signature = "batch-test"
    session.selected_row = 0
    session.result = session.initial_result = result_fixture(q, labels, fields)
    session.initial_prediction = session.result["prediction"].copy()
    return session


def result_fixture(q, labels, fields=None):
    if fields is None:
        fields = np.full((len(q.xyz), len(labels)+1), -8.)
        fields[np.arange(len(q.xyz)), np.arange(len(q.xyz))] = 1.
    allowed = domains(len(q.xyz), labels, q.anchors)
    prediction, _ = decode(np.where(allowed, fields, -np.inf), labels)
    all_labels = np.asarray(labels + ["__unassigned__"])
    ranking = np.array([[name] + [other for other in all_labels if other != name]
                        for name in prediction])
    return dict(prediction=np.array(prediction), ranking=ranking, labels=all_labels,
                fields=fields, xyz=q.xyz.copy(),
                confidence_features={"normalised_full_score_margin": np.ones(len(q.xyz))})


class BatchAnnotationsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.session = session_fixture(self.tmp.name)
        self.calls = []
        def solve(resource, query, cfg, **kwargs):
            self.calls.append(dict(query.anchors))
            return result_fixture(query, resource["prior"].labels)
        self.solver = patch("better_crf.advanced.interactive.solve", side_effect=solve)
        self.solver.start()

    def tearDown(self):
        self.solver.stop()
        self.tmp.cleanup()

    def test_multiple_drafts_do_not_run_solver_or_change_predictions(self):
        before = self.session.state()
        self.session.stage_constraint(1, "RIS")
        draft = self.session.stage_constraint(2, "AIBR")
        self.assertEqual(self.calls, [])
        self.assertEqual(draft["revision"], 0)
        self.assertEqual(draft["pending_count"], 2)
        self.assertEqual([r["prediction"] for r in draft["rois"]],
                         [r["prediction"] for r in before["rois"]])
        self.assertEqual(draft["rois"][1]["pending_identity"], "RIS")
        self.assertEqual(draft["rois"][1]["roi_id"], "native_1")

    def test_one_inference_applies_complete_batch_with_all_anchors(self):
        self.session.stage_constraint(1, "RIS")
        state = self.session.stage_constraint(2, "AIBR")
        result = self.session.infer(expected_draft_revision=state["draft_revision"])
        self.assertEqual(self.calls, [{0: "AVAL", 1: "RIS", 2: "AIBR"}])
        self.assertEqual(result["pending_count"], 0)
        self.assertEqual(result["revision"], 1)
        self.assertEqual(result["rois"][1]["prediction"], "RIS")
        self.assertEqual(result["rois"][2]["prediction"], "AIBR")
        np.testing.assert_array_equal(self.session._fixed_xyz, self.session.query.xyz)

    def test_duplicate_and_anchor_conflicts_leave_draft_intact(self):
        self.session.stage_constraint(1, "RIS")
        before = self.session.state()
        for row, name in [(2, "RIS"), (0, "AVBR"), (2, "AVAL")]:
            with self.assertRaises(ConstraintError):
                self.session.stage_constraint(row, name)
            self.assertEqual(self.session.state(), before)
        with self.assertRaises(ConstraintError):
            self.session.stage_remove(0)
        self.assertEqual(self.calls, [])

    def test_failed_inference_preserves_draft_and_prior_result(self):
        self.session.stage_constraint(1, "RIS")
        before = self.session.state()
        with patch("better_crf.advanced.interactive.solve", side_effect=RuntimeError("solver failed")):
            with self.assertRaises(RuntimeError):
                self.session.infer()
        self.assertEqual(self.session.state(), before)

    def test_discard_only_removes_pending_changes(self):
        self.session.add_constraint(1, "RIS")
        before = self.session.result
        self.session.stage_constraint(2, "AIBR")
        state = self.session.discard_pending()
        self.assertEqual(state["pending_count"], 0)
        self.assertEqual(self.session.constraints.manual, {1: "RIS"})
        self.assertIs(self.session.result, before)
        self.assertEqual(len(self.calls), 1)

    def test_saved_draft_round_trip_keeps_query_inference_consistent(self):
        self.session.add_constraint(1, "RIS")
        self.session.stage_constraint(2, "AIBR")
        saved = self.session.save("draft.json")
        payload = json.loads(Path(saved["path"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["pending_manual_constraints"], {"1": "RIS", "2": "AIBR"})
        self.assertEqual(load_query(saved["query"]).anchors, {0: "AVAL", 1: "RIS"})
        self.assertEqual(saved["pending_count"], 1)
        restored = session_fixture(self.tmp.name)
        result = restored.restore("draft.json")
        self.assertEqual(result["pending_count"], 1)
        self.assertEqual(restored.constraints.manual, {1: "RIS"})
        self.assertEqual(restored.pending_manual, {1: "RIS", 2: "AIBR"})

    def test_atomic_batch_can_swap_fixed_names(self):
        self.session.stage_replace({1: "AVAR", 2: "AVBL"})
        self.session.infer()
        self.session.stage_replace({1: "AVBL", 2: "AVAR"})
        result = self.session.infer()
        self.assertEqual(result["rois"][1]["prediction"], "AVBL")
        self.assertEqual(result["rois"][2]["prediction"], "AVAR")

    def test_stale_tab_cannot_overwrite_pending_edits(self):
        self.session.stage_constraint(1, "RIS", expected_draft_revision=0)
        before = self.session.state()
        with self.assertRaises(ConstraintError):
            self.session.stage_constraint(2, "AIBR", expected_draft_revision=0)
        with self.assertRaises(ConstraintError):
            self.session.infer(expected_draft_revision=0)
        self.assertEqual(self.session.state(), before)
        self.assertEqual(self.calls, [])

    def test_immediate_api_noop_replaces_conflicting_draft(self):
        self.session.add_constraint(1, "RIS")
        self.session.stage_constraint(1, "AIBR")
        self.session.add_constraint(1, "RIS")
        self.assertEqual(self.session.state()["pending_count"], 0)
        self.assertEqual(self.session.constraints.manual, {1: "RIS"})
        self.assertEqual(len(self.calls), 1)


if __name__ == "__main__":
    unittest.main()
