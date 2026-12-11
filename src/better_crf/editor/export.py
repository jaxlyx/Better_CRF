"""Export an annotation snapshot and native-ROI activity as one offline HTML."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .activity import delta_ratio


def snapshot_payload(state, activity_view):
    """Keep full-precision samples; embed raw values once and derive ΔR/R₀ on demand."""
    state = json.loads(json.dumps(state, ensure_ascii=False, allow_nan=False))
    rois = state["rois"]
    if [r["row"] for r in rois] != list(range(len(rois))):
        raise ValueError("Snapshot ROI rows must be contiguous and preserve query order.")
    ids = [str(r["roi_id"]) for r in rois]
    if len(set(ids)) != len(ids):
        raise ValueError("Snapshot native ROI IDs must be unique.")
    meta = activity_view.metadata()
    mapped = [roi in activity_view.lookup for roi in ids]
    meta.update(n_rois=len(rois), mapped_rois=sum(mapped))
    n, t = len(rois), int(meta["n_samples"])
    channels = {}
    for name, source in activity_view.channels.items():
        values = np.full((n, t), np.nan, dtype="<f8")
        for row, roi in enumerate(ids):
            if mapped[row]:
                values[row] = source[activity_view.lookup[roi]]
        baselines = []
        for row in values:
            baseline = delta_ratio(row)[1] if name.startswith("ratio") else None
            baselines.append(baseline)
        channels[name] = dict(
            encoding="float64-le-base64", shape=[n, t],
            data=base64.b64encode(values.tobytes(order="C")).decode("ascii"),
            baselines=baselines,
            finite_counts=np.isfinite(values).sum(axis=1).tolist(),
        )
    return dict(
        format="better_crf_offline_annotation_v1",
        exported_utc=datetime.now(timezone.utc).isoformat(),
        prediction_is_ground_truth=False,
        state=state,
        activity=dict(meta=meta, mapped_rows=mapped, channels=channels),
    )


def write_annotation_html(state, activity_view, path):
    """Write an independent viewer from a captured state; no inference or HTTP calls."""
    from plotly.offline import get_plotlyjs
    # Import the shared page directly, so an editor already running in an older
    # notebook kernel does not retain its cached pre-export server template.
    from .page import make_html

    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".html":
        raise ValueError("The offline annotation filename must end in .html.")
    payload = snapshot_payload(state, activity_view)
    # Escaping '<' prevents a source filename/label from closing the JSON script.
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    text = text.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    client = Path(__file__).with_name("annotation_snapshot_ui.js").read_text(encoding="utf-8")
    snapshot = (
        '<script id="crf21-snapshot-data" type="application/json">' + text + "</script>\n"
        '<script id="crf21-snapshot-app">' + client + "</script>\n"
    )
    html = make_html(get_plotlyjs()).replace(
        '<script id="crf21-activity-app">', snapshot + '<script id="crf21-activity-app">', 1
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(path)
    return path


def refresh_annotation_editor(annotation_run):
    """Upgrade this running editor without rerunning registration or inference.

    Used by the final notebook save cell after source updates. Its session
    object, current predictions, drafts, native ROI joins and mutex survive.
    """
    import importlib
    session = annotation_run.server.session
    if session.__class__.__module__ == "better_crf.advanced.interactive":
        with session._mutex:
            for name in (
                "better_crf.advanced.move_acceleration",
                "better_crf.advanced.joint_assignment",
                "better_crf.advanced.structured_confidence",
                "better_crf.advanced.engine",
                "better_crf.advanced.interactive",
                "better_crf.editor.server",
            ):
                importlib.reload(importlib.import_module(name))
            from ..advanced.interactive import InteractiveSession
            from .server import Handler
            session.__class__ = InteractiveSession
            annotation_run.server.RequestHandlerClass = Handler
    from plotly.offline import get_plotlyjs
    from .page import make_html
    annotation_run.server.html = make_html(get_plotlyjs()).replace(
        'value="interactive_session.json"', 'value="annotations.json"')
    return getattr(annotation_run, "url", "")


def export_annotation_html(annotation_run, path=None):
    """Save CSV/JSON/Query and a viewer of exactly the same annotation revision.

    Works with an already running AnnotationRun, including runs created before
    this export helper was imported. Activity is joined by immutable source ROI
    IDs, and the HTML continues to work after the server/kernel is closed.
    """
    refresh_annotation_editor(annotation_run)
    session = annotation_run.server.session
    path = annotation_run.output_folder / "annotations_viewer.html" if path is None else Path(path)
    with session._mutex:
        saved = session.save("annotations.json")
        state = session.state()
    # Preserve successful annotation saves even if writing the viewer fails.
    annotation_run.saved = saved
    html = write_annotation_html(state, annotation_run.server.activity_view, path)
    annotation_run.saved["html"] = str(html)
    return html
