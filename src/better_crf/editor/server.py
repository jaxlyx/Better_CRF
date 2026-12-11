"""Serve the local fixed-pose CRF 2.1 annotation editor.

Run from the project root:
    better-crf-editor --input my_query.npz --output output/editor
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
from better_crf.advanced.interactive import ConstraintError, InteractiveSession
from better_crf.data import default_resource_folder, read_json
from .activity import ActivityView, build_activity_view

from .page import HTML, make_html


def _plotly_js():
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


class Handler(BaseHTTPRequestHandler):
    server_version = "CRF21Interactive/2.1"

    def _send(self, status, payload, content_type="application/json; charset=utf-8", *, download=None):
        if isinstance(payload, (dict, list)):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        else:
            body = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if size < 0 or size > 1024 * 1024:
            raise ConstraintError("Invalid JSON request size.")
        value = json.loads(self.rfile.read(size).decode("utf-8") if size else "{}")
        if not isinstance(value, dict):
            raise ConstraintError("Request body must be a JSON object.")
        return value

    @property
    def session(self):
        return self.server.session

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in {"/", "/index.html"}:
                self._send(200, self.server.html, "text/html; charset=utf-8")
            elif path == "/health":
                self._send(200, dict(ok=True, version="2.1"))
            elif path == "/state":
                self._send(200, self.session.state())
            elif path == "/progress":
                self._send(200, self.session.progress())
            elif path == "/activity/meta":
                self._send(200, self.server.activity_view.metadata())
            elif path == "/activity":
                params = parse_qs(urlparse(self.path).query)
                value = params.get("row", [])
                if len(value) != 1 or not value[0].isascii() or not value[0].isdigit():
                    raise ValueError("Activity request needs one integer row.")
                self._send(200, self.server.activity_view.trace(int(value[0])))
            elif path in {
                "/artifacts/annotations.csv", "/artifacts/annotations.json",
                "/artifacts/annotations.query.npz", "/artifacts/annotation_editor.html",
                "/artifacts/annotation_run.json", "/artifacts/annotations_viewer.html",
            }:
                name = path.rsplit("/", 1)[1]
                artifact = self.session.output_folder / name
                if not artifact.is_file():
                    self._send(404, dict(error="Save the annotations before downloading this file."))
                else:
                    self._send(200, artifact.read_bytes(), "application/octet-stream", download=name)
            else:
                self._send(404, dict(error="Unknown endpoint."))
        except (ValueError, KeyError, TypeError) as exc:
            self._send(400, dict(error=str(exc), type=type(exc).__name__))
        except Exception as exc:
            self._send(500, dict(error=str(exc), type=type(exc).__name__))

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/constraints":
                action = body.get("action", "add")
                progress = dict(progress_id=body.get("progress_id"))
                if action == "add":
                    payload = self.session.add_constraint(body["row"], body["identity"], **progress)
                elif action == "remove":
                    payload = self.session.remove_constraint(body["row"], **progress)
                elif action == "clear":
                    payload = self.session.clear_constraints(**progress)
                elif action == "stage":
                    payload = self.session.stage_constraint(body["row"], body["identity"],
                        expected_draft_revision=body.get("draft_revision"))
                elif action == "stage_remove":
                    payload = self.session.stage_remove(body["row"],
                        expected_draft_revision=body.get("draft_revision"))
                elif action == "stage_replace":
                    payload = self.session.stage_replace(body["manual"],
                        expected_draft_revision=body.get("draft_revision"))
                elif action == "stage_clear":
                    payload = self.session.stage_replace({},
                        expected_draft_revision=body.get("draft_revision"))
                elif action == "discard":
                    payload = self.session.discard_pending(
                        expected_draft_revision=body.get("draft_revision"))
                else:
                    raise ConstraintError("Unknown constraint action.")
            elif path == "/infer":
                payload = self.session.infer(progress_id=body.get("progress_id"),
                    expected_draft_revision=body.get("draft_revision"))
            elif path == "/select":
                payload = self.session.set_selected(body.get("row"))
            elif path == "/save":
                payload = self.session.save(body.get("path"))
            elif path == "/load":
                payload = self.session.restore(body.get("path"), progress_id=body.get("progress_id"))
            else:
                self._send(404, dict(error="Unknown endpoint."))
                return
            self._send(200, payload)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            self._send(400, dict(error=str(exc), type=type(exc).__name__))
        except Exception as exc:
            self._send(500, dict(error=str(exc), type=type(exc).__name__))

    def log_message(self, fmt, *args):
        return


def create_server(session, host="127.0.0.1", port=8765, *, html=None,
                  display_activity=None, activity_view=None):
    if activity_view is None:
        try:
            activity_view = build_activity_view(session, display_activity)
        except Exception as exc:
            if display_activity is not None:
                raise
            activity_view = ActivityView(session.query.roi_id,
                note="自动活动来源未通过核对："+str(exc)+"；可用 --display-activity 显式指定。")
    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.session = session
    server.activity_view = activity_view
    server.html = make_html(_plotly_js()) if html is None else html
    return server


def start_background(session, port=8765, *, display_activity=None, activity_view=None):
    """Notebook entry point; call server.shutdown() when finished."""
    server = create_server(session, port=port, display_activity=display_activity,
                           activity_view=activity_view)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--resource", type=Path, default=default_resource_folder(ROOT))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", default="auto", choices=["auto", "npz", "h5", "hdf5",
                                                          "csv", "tsv", "json"])
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--activity", type=Path)
    parser.add_argument("--display-activity", type=Path,
        help="Display-only Session-H5 or NPZ with native roi_id and stored ratio; CRF inputs unchanged.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--coordinate-frame", choices=["native", "AP_DV_LR"])
    parser.add_argument("--registration", choices=["auto", "anchors", "blind"], default="auto")
    parser.add_argument("--scale-normalization", choices=["rms", "none"], default="rms",
        help="Match centered RMS spread to the training mean; none retains supplied scale.")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive.")
    torch.set_num_threads(args.torch_threads)
    print("Preparing CRF 2.1 initial pose and activity features…", flush=True)
    session = InteractiveSession(args.input, args.resource, args.output,
        file_type=args.type, anchors=read_json(args.anchors) if args.anchors else None,
        activity_file=args.activity, config=read_json(args.config) if args.config else None,
        coordinate_frame=args.coordinate_frame, registration=args.registration,
        scale_normalization=args.scale_normalization)
    httpd = create_server(session, args.host, args.port, display_activity=args.display_activity)
    address = f"http://{args.host}:{httpd.server_address[1]}/"
    print("CRF 2.1 editor:", address, flush=True)
    print("Initial inference:", round(session.initial_seconds, 2), "seconds", flush=True)
    if args.open_browser:
        import webbrowser
        webbrowser.open(address)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
