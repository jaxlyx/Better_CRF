"""Geometry normalization must preserve correspondences and agree across entry points."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from better_crf import Model
from better_crf.advanced.engine import Config21
from better_crf.advanced.interface import predict_file
from better_crf.advanced.interactive import ConstraintError, InteractiveSession
from better_crf.data import Query, load_query, save_query, write_json
from better_crf.geometry import centered_rms_radius, normalize_scale, registration_poses
from better_crf.preprocessing import infer_query


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.reference = np.random.default_rng(2511).normal(size=(9, 3)) * [12., 5., 3.]
        self.labels = [f"N{index}" for index in range(len(self.reference))]
        self.resource = dict(prior=SimpleNamespace(labels=self.labels),
                             positions={"position_mean": self.reference})
        self.config = Config21(shared_pose=False)
        self.model_folder = self.root / "model"
        write_json(self.model_folder / "metadata.json", {"signature": "geometry-test"})
        self.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def query(self, *, native=True, anchors=True):
        rotation, _ = np.linalg.qr(np.random.default_rng(2026).normal(size=(3, 3)))
        query = Query(
            xyz=self.reference @ rotation * 3. + [130., -53., 11.],
            roi_id=np.array([f"roi_{index * 7}" for index in range(len(self.reference))]),
            anchors={index: self.labels[index] for index in range(4)} if anchors else {},
            coordinate_frame="native" if native else "AP_DV_LR",
            activity=np.arange(len(self.reference)*8, dtype=float).reshape(-1, 8),
            time=np.arange(8, dtype=float), velocity=np.ones(8)).validate()
        return query

    def solver(self, resource, query, config, **kwargs):
        self.calls.append(query)
        labels = np.asarray(self.labels + ["__unassigned__"])
        fields = np.zeros((len(query.xyz), len(labels)))
        distances = cdist(query.xyz, self.reference)
        matched_rows, matched_columns = linear_sum_assignment(distances)
        score = -float(distances[matched_rows, matched_columns].sum())
        return dict(
            xyz=query.xyz.copy(), prediction=np.asarray(self.labels),
            ranking=np.asarray([list(labels[index:index+1]) +
                                list(np.delete(labels, index)) for index in range(len(query.xyz))]),
            labels=labels, states=np.arange(len(query.xyz)), fields=fields, beliefs=fields.copy(),
            confidence_features={"normalised_full_score_margin": np.ones(len(query.xyz))},
            diagnostics={"final_score_parts": {"total": score}})

    def test_isotropic_scale_is_translation_and_rotation_invariant(self):
        query = self.query()
        original = query.xyz.copy()
        scaled, report = normalize_scale(query.xyz, self.reference)
        self.assertAlmostEqual(report["scale_factor"], 1./3.)
        self.assertAlmostEqual(centered_rms_radius(scaled), centered_rms_radius(self.reference))
        np.testing.assert_allclose(cdist(scaled, scaled), cdist(original, original)/3., atol=1e-12)
        np.testing.assert_allclose(scaled.mean(0), original.mean(0), atol=1e-12)
        np.testing.assert_array_equal(query.xyz, original)

    def test_scale_then_anchor_registration_recovers_known_cloud(self):
        query = self.query()
        result, prepared, alternatives = infer_query(
            self.resource, query, self.config, solver=self.solver)
        np.testing.assert_allclose(result["xyz"], self.reference, atol=1e-11)
        report = result["preprocessing"]
        np.testing.assert_allclose(query.xyz @ report["matrix"] + report["offset"],
                                   result["xyz"], atol=1e-11)
        self.assertEqual(alternatives, [])
        self.assertEqual(report["pose_method"], "declared_anchors")
        self.assertEqual(prepared.coordinate_unit, "empirical_um_like_not_physical_calibration")
        self.assertEqual(prepared.anchors, query.anchors)
        self.assertIs(prepared.activity, query.activity)
        np.testing.assert_array_equal(prepared.roi_id, query.roi_id)

    def test_blind_registration_recovers_scaled_rotated_and_translated_cloud(self):
        query = self.query(anchors=False)
        result, _, alternatives = infer_query(
            self.resource, query, self.config, features={}, solver=self.solver)
        self.assertGreater(len(alternatives), 1)
        self.assertLess(float(cdist(result["xyz"], self.reference).min(1).max()), 1e-8)
        self.assertFalse(result["pose_hypotheses"]["orientation_verified"])

    def test_declared_aligned_pose_is_kept_unless_explicitly_overridden(self):
        query = self.query(native=False, anchors=False)
        result, _, _ = infer_query(self.resource, query, self.config, solver=self.solver)
        expected, _ = normalize_scale(query.xyz, self.reference)
        np.testing.assert_array_equal(result["xyz"], expected)
        self.assertEqual(result["preprocessing"]["pose_method"], "declared_AP_DV_LR")
        result, _, _ = infer_query(self.resource, query, self.config, registration="blind",
                                  features={}, solver=self.solver)
        self.assertEqual(result["preprocessing"]["pose_method"], "blind")

    def test_exported_query_is_not_rescaled_on_reuse(self):
        result, prepared, _ = infer_query(
            self.resource, self.query(), self.config, solver=self.solver)
        path = self.root / "normalized.npz"
        save_query(path, prepared)
        reused, _, _ = infer_query(self.resource, load_query(path), self.config, solver=self.solver)
        self.assertEqual(reused["preprocessing"]["scale"]["scale_factor"], 1.)
        np.testing.assert_array_equal(reused["xyz"], result["xyz"])

    def test_none_retains_supplied_geometry_for_small_fields_of_view(self):
        query = self.query(native=False)
        result, _, _ = infer_query(self.resource, query, self.config,
                                  scale_normalization="none", solver=self.solver)
        np.testing.assert_array_equal(result["xyz"], query.xyz)
        self.assertEqual(result["preprocessing"]["output_coordinate_unit"], "um")

    def test_invalid_modes_partial_anchors_and_degenerate_geometry_fail(self):
        query = self.query()
        with self.assertRaisesRegex(ValueError, "scale_normalization"):
            infer_query(self.resource, query, self.config, scale_normalization="invalid")
        with self.assertRaisesRegex(ValueError, "registration"):
            infer_query(self.resource, query, self.config, registration="invalid")
        query.anchors = {0: self.labels[0]}
        with self.assertRaisesRegex(ValueError, "anchors"):
            infer_query(self.resource, query, self.config)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            normalize_scale(np.zeros((5, 3)), self.reference)
        with self.assertRaisesRegex(ValueError, "noncollinear"):
            registration_poses(np.arange(9).reshape(3, 3), self.reference)

    def test_rectangular_registration_keeps_extra_source_rois(self):
        source = np.vstack([self.reference, [[50., 60., 80.]]])
        poses = registration_poses(source, self.reference, maximum=2, iterations=3)
        self.assertTrue(poses)
        self.assertTrue(all(pose["xyz"].shape == source.shape for pose in poses))

    def test_python_file_and_editor_use_identical_preprocessing(self):
        query = self.query()
        model = object.__new__(Model)
        model.priors, model.config, model.resource_folder = (
            self.resource, self.config, self.model_folder)
        with patch("better_crf.api.solve", side_effect=self.solver):
            python_result = model.predict(query)
        source = self.root / "query.npz"
        save_query(source, query)
        with patch("better_crf.advanced.interface.load", return_value=self.resource), \
                patch("better_crf.advanced.interface.solve", side_effect=self.solver):
            _, file_result = predict_file(source, self.model_folder, self.root/"file",
                                          config=self.config)
        with patch("better_crf.advanced.interactive.load", return_value=self.resource), \
                patch("better_crf.advanced.interactive.feature_inputs", return_value={}), \
                patch("better_crf.advanced.interactive.solve", side_effect=self.solver):
            session = InteractiveSession(source, self.model_folder, self.root/"editor",
                                         config=self.config)
            session.add_constraint(4, self.labels[4])
            session.save("annotations.json")
        np.testing.assert_array_equal(python_result["xyz"], file_result["xyz"])
        np.testing.assert_array_equal(python_result["xyz"], session._fixed_xyz)
        np.testing.assert_array_equal(session.result["xyz"], session._fixed_xyz)
        self.assertAlmostEqual(session.state()["preprocessing"]["scale"]["scale_factor"], 1./3.)
        for folder in ["file", "editor"]:
            saved = load_query(self.root/folder/"preprocessed.query.npz")
            np.testing.assert_array_equal(saved.xyz, session._fixed_xyz)
            self.assertTrue((self.root/folder/"preprocessing.json").exists())
            with np.load(self.root/folder/"preprocessing_geometry.npz") as geometry:
                np.testing.assert_array_equal(geometry["xyz_raw"], query.xyz)

    def test_session_resume_keeps_new_geometry_and_rejects_scale_change(self):
        query = self.query(native=False, anchors=False)
        source = self.root/"query.npz"
        save_query(source, query)
        with patch("better_crf.advanced.interactive.load", return_value=self.resource), \
                patch("better_crf.advanced.interactive.feature_inputs", return_value={}), \
                patch("better_crf.advanced.interactive.solve", side_effect=self.solver):
            session = InteractiveSession(source, self.model_folder, self.root/"editor",
                                         config=self.config)
            session.save("annotations.json")
            restored = InteractiveSession(source, self.model_folder, self.root/"editor",
                                          config=self.config)
            restored.restore("annotations.json")
            changed = InteractiveSession(source, self.model_folder, self.root/"editor",
                                         config=self.config, scale_normalization="none")
            with self.assertRaises(ConstraintError):
                changed.restore("annotations.json")
        np.testing.assert_array_equal(restored._fixed_xyz, session._fixed_xyz)

    def test_query_h5_keeps_metadata_for_dataset_and_attribute_layouts(self):
        for dataset in [False, True]:
            path = self.root/f"query_{dataset}.h5"
            with h5py.File(path, "w") as handle:
                handle["xyz"] = self.reference
                if dataset:
                    handle["metadata_json"] = '{"scale_applied": true}'
                else:
                    handle.attrs["metadata_json"] = '{"scale_applied": true}'
            self.assertIs(load_query(path).metadata["scale_applied"], True)


if __name__ == "__main__":
    unittest.main()
