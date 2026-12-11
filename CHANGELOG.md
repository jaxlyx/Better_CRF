# Changelog

## 2.2.0 - 2026-12-11

### Added

- Shared geometric preprocessing for Python prediction, file prediction, the CLI
  and annotation sessions, with an exported affine transform and source geometry.
- Staged batch annotations, one inference transaction for the complete draft,
  atomic identity swaps, draft save/restore and stale-edit protection.
- Float64 CUDA evaluation of complete swap/three-cycle neighborhoods, candidate
  caching, runtime diagnostics and a CPU fallback when memory is insufficient.
- Independent offline annotation HTML with embedded Plotly, native-ROI activity,
  ratio/DeltaR/R0, behavior, trace export, support filtering and knowledge notes.
- Source-linked display-only notes for all 191 bundled neuronal identities.
- W2 activity and W3 explorer conversion helpers and a configurable notebook.
- Regression tests and a distribution-version consistency/checksum utility.

### Changed

- `scale_normalization="rms"` is now the default for the public inference and
  annotation entry points. It matches centered RMS radius to the training mean
  using one isotropic factor. Predictions can change for the same input file.
- Set `scale_normalization="none"` to retain a calibrated scale, especially for
  cropped or sparse fields of view. Empirical scaling is not physical calibration.
- The editor keeps both plots in the desktop viewport, supports marker sizing,
  highlights behavior and synchronizes cloud/list filtering by assigned support.
- Public annotation/conversion notebooks use configurable paths and omit local
  recording outputs. The two core notebooks retain their intended saved evidence.

### Fixed

- Blind registration now handles more input ROIs than atlas points without a
  rectangular-assignment broadcasting error and retains every input row.
- Explicit `blind`/`anchors` registration is respected for declared aligned input.
- Query-H5 reads UTF-8 `metadata_json` from either a dataset or a root attribute.
- Fitted resources retain exact bytes on Windows checkouts, preventing automatic
  line-ending conversion from invalidating JSON/resource checksums.
- Failed batch inference preserves the prior result and complete pending draft.

### Model and evidence scope

The fitted CRF model remains 2.1. Numeric priors, selected weights, search
candidates and solver budgets were not retrained or reduced for this release.
The distribution metadata and its signature identify package 2.2.0 separately.
The saved 79.58% held-out Top1 result predates default RMS preprocessing; accuracy
under the new default has not been independently re-estimated. Relative support
is not calibrated accuracy. Existing session signatures can differ after a
package/preprocessing update; keep old outputs and use a new output directory.

## 2.1.1 - 2026-11-18

- Portable fitted CRF 2.1 deployment, checked lossless prior parts, public
  Python/CLI interfaces and the local ratio/behavior annotation workflow.
- The existing `v2.1.1` tag is retained at its original commit. Later editor
  progress/Top5 changes on `main` are included in 2.2.0.
