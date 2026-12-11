"""One-file notebook workflow: infer, export, and open the manual editor."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
import json

from .api import Model

INPUT_TYPES = ("auto", "npz", "h5", "hdf5", "csv", "tsv", "json")


@dataclass
class AnnotationRun:
    """A running local editor and its exported annotation files."""

    server: object
    output_folder: Path
    url: str
    editor_html: Path
    saved: dict

    @property
    def csv(self):
        return Path(self.saved["csv"])

    @property
    def session_file(self):
        return Path(self.saved["path"])

    @property
    def query_file(self):
        return Path(self.saved["query"])

    def save(self):
        """Export the current state, including any edits made in the website."""
        self.saved = self.server.session.save("annotations.json")
        return self.saved

    def export_html(self, path=None):
        """Save annotations and an independent three-dimensional/activity HTML."""
        from .editor.export import export_annotation_html
        return export_annotation_html(self, path)

    def close(self):
        """Stop only this run's local server."""
        self.server.shutdown()
        self.server.server_close()


def run_annotation(input_file, output_folder, *, file_type="auto", display_activity=None,
                   activity_file=None, anchors=None, coordinate_frame=None,
                   registration="auto", scale_normalization="rms",
                   resource=None, config=None, port=0, resume=True):
    """Infer once, save CSV/JSON/NPZ, and start the ratio/behavior annotation site.

    Input formats follow the Query interface protocol. Session-H5 recordings
    can be supplied as display_activity; they are not silently treated as
    physically calibrated static point clouds. The HTML file reopens this
    local website while this process/notebook kernel is running.
    """
    kind = str(file_type).lower()
    if kind not in INPUT_TYPES:
        raise ValueError("file_type must be one of " + ", ".join(INPUT_TYPES))
    source = Path(input_file).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output = Path(output_folder).expanduser().resolve()
    saved_path = output / "annotations.json"
    if saved_path.exists() and not resume:
        raise FileExistsError("The output contains annotations.json; use a new folder or resume=True.")
    if display_activity is not None and not Path(display_activity).is_file():
        raise FileNotFoundError(display_activity)
    model = Model(resource=resource, config=config)
    server = model.edit(
        source, output, port=port, display_activity=display_activity,
        file_type=kind, activity_file=activity_file, anchors=anchors,
        coordinate_frame=coordinate_frame, registration=registration,
        scale_normalization=scale_normalization)
    try:
        if saved_path.exists():
            # Signature checks protect existing edits from another input/model.
            server.session.restore(saved_path)
        saved = server.session.save("annotations.json")
        # The page's Save button updates the same CSV shown by the notebook.
        server.html = server.html.replace('value="interactive_session.json"',
                                          'value="annotations.json"')
        url = f"http://127.0.0.1:{server.server_port}/"
        html_path = output / "annotation_editor.html"
        html_path.write_text(
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>打开神经元交互标注</title>'
            '<style>body{max-width:780px;margin:60px auto;padding:20px;'
            'font:17px/1.8 system-ui,"Microsoft YaHei",sans-serif}'
            'a{color:#2563eb}code{background:#eef2f7;padding:3px 6px}</style>'
            '<h1>神经元交互标注</h1>'
            f'<p><a href="{escape(url)}">打开三维标注网站 · ratio 与行为</a></p>'
            '<p>请保持生成本文件的 Notebook 内核或 Python 进程运行。'
            '停止后重新运行 Notebook，即可恢复相同输入、模型和输出目录的已保存标注。</p>'
            '<p>在网站点击“保存 JSON / CSV / NPZ”后，会更新本目录中的 '
            '<code>annotations.csv</code>、<code>annotations.json</code> 和 '
            '<code>annotations.query.npz</code>。</p>'
            f'<p>本地地址：<a href="{escape(url)}">{escape(url)}</a></p>'
            '</html>', encoding="utf-8")
        manifest = dict(
            format="better_crf_annotation_run_v1", input_file=str(source),
            file_type=kind, url=url, editor_html=html_path.name,
            csv=Path(saved["csv"]).name, session=Path(saved["path"]).name,
            query=Path(saved["query"]).name,
            preprocessing="preprocessing.json", scale_normalization=scale_normalization,
            website_requires_running_kernel=True, saved_session_resumable=True)
        (output / "annotation_run.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return AnnotationRun(server, output, url, html_path, saved)
    except Exception:
        server.shutdown()
        server.server_close()
        raise
