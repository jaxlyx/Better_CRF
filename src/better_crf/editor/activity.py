"""Display-only, native-ROI joined activity. Does not change CRF inputs or scores."""
from __future__ import annotations

import json
from pathlib import Path
import threading

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
COLORS = {"forward": "#26896a", "reversal": "#d6575e", "omegaturn": "#8a69c5",
          "pushback": "#dc9b30", "circle": "#2a94b5", "pause": "#7c8799",
          "unknown": "#b8c0cb", "laser": "#e37535"}
NAMES = {"forward": "前进", "reversal": "后退", "omegaturn": "Ω 转弯",
         "pushback": "pushback", "circle": "盘旋", "pause": "暂停",
         "unknown": "未标注", "laser": "激光"}


def strings(values):
    return np.asarray(values).astype(str)


def nullable(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def delta_ratio(values):
    """20th percentile of finite samples; never fill gaps or divide by zero."""
    values = np.asarray(values, float)
    valid = values[np.isfinite(values)]
    baseline = float(np.percentile(valid, 20)) if len(valid) else None
    if baseline is None or baseline <= 1e-12:
        return np.full_like(values, np.nan), baseline
    return (values - baseline) / baseline, baseline


class ActivityView:
    """Immutable recording arrays, tiny per-ROI cached JSON payloads."""

    def __init__(self, roi_ids, *, source="", source_ids=None, volume_id=None,
                 channels=None, time=None, events=None, behavior_status="无行为记录",
                 note="", channel_labels=None, time_status="原始 volume 编号"):
        self.roi_ids = strings(roi_ids)
        self.source = str(source)
        self.note = note
        self.behavior_status = behavior_status
        self.time_status = time_status
        self.channels = {}
        self.channel_labels = channel_labels or {}
        self._cache = {}
        self._lock = threading.Lock()
        self.events = events or []
        self.time = None
        self.volume = np.array([], int)
        self.volume_is_sample_index = False
        self.lookup = {}
        if channels:
            source_ids = strings(source_ids)
            if source_ids.ndim != 1 or len(set(source_ids)) != len(source_ids):
                raise ValueError("Display recording ROI IDs must be unique.")
            self.lookup = {roi: i for i, roi in enumerate(source_ids)}
            self.volume = np.asarray(volume_id)
            if (self.volume.ndim != 1 or not len(self.volume)
                    or self.volume.dtype.kind not in "iu" or np.any(np.diff(self.volume) <= 0)):
                raise ValueError("Display recording needs strictly increasing native integer volume IDs.")
            for key, value in channels.items():
                value = np.array(value, dtype=float, copy=True)
                if value.shape != (len(source_ids), len(self.volume)):
                    raise ValueError("Display signals must share native ROI and volume axes.")
                value[~np.isfinite(value)] = np.nan
                value.flags.writeable = False
                self.channels[key] = value
            if time is not None:
                time = np.asarray(time, float)
                if (time.shape != self.volume.shape or not np.isfinite(time).all()
                        or np.any(np.diff(time) <= 0)):
                    raise ValueError("Display time must be verified, strictly increasing seconds.")
                self.time = time
            if not set(self.roi_ids).intersection(self.lookup):
                raise ValueError("No native ROI IDs match the display recording.")
            for event in self.events:
                a, b = event["start"], event["end"]
                if not 0 <= a < b <= len(self.volume):
                    raise ValueError("Behavior event lies outside the display sample axis.")
        self.x = self.time if self.time is not None else self.volume.astype(float)

    def metadata(self):
        return dict(available=bool(self.channels), source=self.source, note=self.note,
            behavior_status=self.behavior_status, time_status=self.time_status,
            x_label="采集时间 (s)" if self.time is not None else
                    "样本索引" if self.volume_is_sample_index else "原始 volume 编号",
            x=nullable(self.x), volume_id=self.volume.tolist(),
            channels=[dict(key=key, label=self.channel_labels.get(key, key),
                           is_ratio=key.startswith("ratio")) for key in self.channels],
            events=self.events, mapped_rois=sum(roi in self.lookup for roi in self.roi_ids),
            n_rois=len(self.roi_ids), n_samples=len(self.volume),
            signal_gaps_preserved=True, model_inputs_changed=False,
            colors=COLORS, names=NAMES)

    def trace(self, row):
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < len(self.roi_ids):
            raise ValueError("Activity row must be an in-range integer.")
        with self._lock:
            if row in self._cache:
                return self._cache[row]
            roi = str(self.roi_ids[row])
            series = {}
            if roi in self.lookup:
                for key, matrix in self.channels.items():
                    values = matrix[self.lookup[roi]]
                    drr, baseline = delta_ratio(values) if key.startswith("ratio") else (
                        np.full_like(values, np.nan), None)
                    series[key] = dict(raw=nullable(values), drr=nullable(drr), baseline=baseline,
                        finite_count=int(np.isfinite(values).sum()))
            payload = dict(row=row, roi_id=roi, available=bool(series), series=series,
                note="" if series else self.note or "该原始 ROI 没有匹配的活动数据。")
            self._cache[row] = payload
            return payload


def state_events(states, volume, *, kind="behavior"):
    """Run boundaries are half-open sample indices. Never bridge absent volumes."""
    states = strings(states)
    if states.shape != volume.shape:
        raise ValueError("Behavior must share the native volume axis.")
    events = []
    start = 0
    for stop in range(1, len(states) + 1):
        if stop == len(states) or states[stop] != states[start] or volume[stop] != volume[stop-1] + 1:
            name = str(states[start]).strip().lower() or "unknown"
            events.append(dict(name=name, start=start, end=stop, kind=kind))
            start = stop
    return events


def read_session_view(path, roi_ids):
    """Read stored ratio by dataset key, manual states and acquisition clock."""
    with h5py.File(path, "r") as h:
        tier = "aligned" if "aligned/ratio" in h else "denoised"
        group = h[tier]
        ids = strings(group.attrs["neuron_ids"])
        volume = np.asarray(group["volume_numbers"][:])
        channels, labels = {}, {}
        for candidate, title in (("aligned", "存储 ratio · aligned"),
                                 ("denoised", "存储 ratio · denoised")):
            if candidate + "/ratio" not in h:
                continue
            g = h[candidate]
            np.testing.assert_array_equal(volume, g["volume_numbers"][:])
            # Dataset names, rather than HDF5 enumeration order, define the ROI join.
            if set(g["ratio"].keys()) != set(ids):
                raise ValueError("Session ratio datasets disagree with native neuron IDs.")
            channels["ratio_" + candidate] = np.stack([g["ratio"][roi][:] for roi in ids])
            labels["ratio_" + candidate] = title
        states_key = "behavior_motion_state_manual"
        status = "逐 volume 人工行为标注"
        if states_key in group:
            states = group[states_key].asstr()[:]
            events = state_events(states, volume)
        else:
            events, status = [], "无人工行为标注"
        if "laser_on" in group:
            laser = np.asarray(group["laser_on"][:], float)
            if laser.shape != volume.shape:
                raise ValueError("Laser states and volume axes disagree.")
            for event in state_events(np.where(np.isfinite(laser) & (laser > 0), "laser", "off"), volume):
                if event["name"] == "laser":
                    events.append(dict(event, kind="stimulus"))
        time = None
        time_status = "未提供可核验采集时间，使用原始 volume 编号"
        # Reuse the previously verified independent LabJack clock check.
        if ("processing_history/ir_behavior_update_20261109/volume_timestamp_end" in h
                and "raw/labjack" in h and "raw/neuron/volume_number" in h):
            from .clock import recover_volume_time
            supported = np.isin(volume, h["raw/neuron/volume_number"][:])
            time, audit = recover_volume_time(h, volume, supported)
            time_status = "采集 volume 结束时间；已通过 LabJack 时钟交叉校验"
        raw_note = ""
        # Display every recorded volume; mask originally absent neuron volumes,
        # including upstream denoiser fills where the raw signal is unavailable.
        if "raw/neuron/volume_number" in h:
            supported = np.isin(volume, h["raw/neuron/volume_number"][:])
            for matrix in channels.values():
                matrix[:, ~supported] = np.nan
            raw_note = f"保留全部 {len(volume)} 个 volume；无原始神经信号的 {int((~supported).sum())} 个 volume 留空。"
    return ActivityView(roi_ids, source=path, source_ids=ids, volume_id=volume, time=time,
        channels=channels, events=events, behavior_status=status, channel_labels=labels,
        note=raw_note, time_status=time_status)


def read_npz_view(path, roi_ids, query=None):
    with np.load(path, allow_pickle=False) as z:
        a = {key: z[key] for key in z.files}
    ids = a.get("roi_id")
    if ids is None:
        raise ValueError("Activity display NPZ needs explicit native roi_id.")
    metadata = json.loads(str(a.get("metadata_json", "{}")))
    channels, labels = {}, {}
    if "ratio" in a:
        channels["ratio_stored"] = a["ratio"]
        labels["ratio_stored"] = "存储 ratio"
    if "reference" in a and "calcium" in a:
        red, green = np.asarray(a["reference"], float), np.asarray(a["calcium"], float)
        ratio = np.full_like(red, np.nan)
        np.divide(green, red, out=ratio, where=np.isfinite(green) & np.isfinite(red) & (red > 0))
        channels["ratio_computed"] = ratio
        labels["ratio_computed"] = "计算 ratio · calcium / reference"
    if not channels and "activity" in a:
        declared = metadata.get("activity_signal")
        key = "ratio_stored" if declared in {"ratio", "stored_ratio"} else "activity"
        channels[key] = a["activity"]
        labels[key] = "存储 ratio" if key.startswith("ratio") else "输入 activity（未声明为 ratio）"
    if not channels:
        return ActivityView(roi_ids, note="该文件没有活动信号。")
    t = len(next(iter(channels.values()))[0])
    volume = a.get("volume_id")
    if volume is None:
        # Explicit sample indices, never label them as native volume IDs.
        volume = np.arange(t)
        note = "未提供原始 volume ID；横轴仅为样本索引。"
    else:
        note = ""
    events, status = [], "无行为记录"
    if "behavior" in a:
        events = state_events(a["behavior"], volume)
        status = "输入逐样本行为标签"
    elif "velocity" in a:
        v = np.asarray(a["velocity"], float)
        names = np.full(v.shape, "unknown", dtype="<U12")
        good = np.isfinite(v)
        names[good & (v > 0)], names[good & (v < 0)], names[good & (v == 0)] = "forward", "reversal", "pause"
        events, status = state_events(names, volume), "由输入有符号 velocity/状态划分"
    else:
        # w3 source-exported event convention: native volume start + duration.
        # No forward state is inferred for unlabelled intervals.
        covered = np.zeros(t, bool)
        for field, kind in (("behavior_events", "behavior"), ("stimulus_intervals", "stimulus")):
            for name, intervals in metadata.get(field, {}).items():
                for start, duration in intervals:
                    indices = np.flatnonzero((volume >= start) & (volume < start + duration))
                    if not len(indices):
                        continue
                    # Handle nonconsecutive volume IDs as separate contiguous runs.
                    runs = state_events(np.repeat(name, len(indices)), volume[indices])
                    for event in runs:
                        events.append(dict(name=name, start=int(indices[event["start"]]),
                                           end=int(indices[event["end"]-1]+1), kind=kind))
                    if kind == "behavior":
                        covered[indices] = True
        if any(e["kind"] == "behavior" for e in events):
            for event in state_events(np.where(covered, "covered", "unknown"), volume):
                if event["name"] == "unknown":
                    events.append(event)
            status = "源文件 volume 事件区间；空白区间为未标注"
            note += " " + metadata.get("event_axis_status", "")
    time = a.get("time")
    view = ActivityView(roi_ids, source=path, source_ids=ids, volume_id=volume,
        time=time, channels=channels, events=events, behavior_status=status,
        note=note.strip(), channel_labels=labels,
        time_status="输入 Query 的秒时间轴" if time is not None else "原始 volume 编号")
    if "volume_id" not in a and time is None:
        view.volume_is_sample_index = True
        view.time_status = "样本索引，未提供采集时间或原始 volume ID"
    return view


def build_activity_view(session, source=None):
    """Explicit source wins; discover only declared provenance, never a directory's first H5."""
    query = session.query
    if source is not None:
        source = Path(source).resolve()
        if source.suffix.lower() in {".h5", ".hdf5"}:
            return read_session_view(source, query.roi_id)
        return read_npz_view(source, query.roi_id, query)
    source = query.metadata.get("input_source")
    if source and Path(source).is_file():
        return read_session_view(Path(source), query.roi_id)
    input_file = Path(session.input_file)
    if input_file.suffix.lower() == ".npz":
        view = read_npz_view(input_file, query.roi_id, query)
        if view.channels:
            return view
    if query.activity is not None:
        n, t = query.activity.shape
        events = []
        volume = query.volume_id if query.volume_id is not None else np.arange(t)
        status = "无行为记录"
        if query.velocity is not None:
            names = np.full(t, "unknown", dtype="<U12")
            v = query.velocity
            good = np.isfinite(v)
            names[good & (v > 0)], names[good & (v < 0)], names[good & (v == 0)] = "forward", "reversal", "pause"
            events = state_events(names, volume)
            status = "由输入有符号 velocity/状态划分"
        view = ActivityView(query.roi_id, source=input_file, source_ids=query.roi_id,
            channels={"activity": query.activity}, volume_id=volume, time=query.time,
            events=events, behavior_status=status,
            channel_labels={"activity": "输入 activity（未声明为 ratio）"},
            note="可通过 --display-activity 指定包含存储 ratio 的源文件。")
        view.volume_is_sample_index = query.volume_id is None
        return view
    return ActivityView(query.roi_id, note="输入未提供可匹配的活动数据。")


def activity_preview_figure(view, row=0):
    """Notebook entry point for the same native-ROI data served by the editor."""
    import plotly.graph_objects as go
    meta, trace = view.metadata(), view.trace(row)
    fig = go.Figure()
    if trace["series"]:
        key = next(iter(trace["series"]))
        is_ratio = key.startswith("ratio")
        values = trace["series"][key]["drr" if is_ratio else "raw"]
        x, y, ids = [], [], []
        for i, value in enumerate(values):
            if i and view.volume[i] != view.volume[i-1] + 1:
                x.append((view.x[i-1]+view.x[i])/2); y.append(None); ids.append(None)
            x.append(view.x[i]); y.append(value); ids.append(int(view.volume[i]))
        fig.add_trace(go.Scatter(x=x, y=y, customdata=ids, mode="lines",
            name=view.channel_labels.get(key, key), connectgaps=False,
            line=dict(color="#c02670", width=1.3),
            hovertemplate="volume %{customdata}<br>%{y:.5g}<extra></extra>"))
        seen = set()
        for event in meta["events"]:
            name = event["name"]
            if name == "unknown":
                continue
            a, b = event["start"], event["end"]
            step = np.median(np.diff(view.x)) if len(view.x) > 1 else 1
            color = COLORS.get(name, "#7c8799")
            fig.add_vrect(x0=view.x[a]-step/2, x1=view.x[b-1]+step/2,
                          fillcolor=color, opacity=.12, line_width=0)
            if name not in seen:
                fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                    marker=dict(color=color), name=NAMES.get(name, name)))
                seen.add(name)
        ylabel = "ΔR/R₀" if is_ratio else "activity"
    else:
        ylabel = "ratio"
        fig.add_annotation(text=trace["note"], x=.5, y=.5, xref="paper", yref="paper",
                           showarrow=False)
    fig.update_layout(template="plotly_white", height=380,
        title=f"原始 ROI {trace['roi_id']} · {meta['behavior_status']}",
        xaxis_title=meta["x_label"], yaxis_title=ylabel,
        margin=dict(t=60, l=60, r=20, b=50))
    return fig
