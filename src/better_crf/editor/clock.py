"""Session-H5 acquisition clock validation; no timing is fabricated."""
import numpy as np

def recover_volume_time(h, volumes, supported):
    """Recover archived volume-end times and verify the recorded LabJack clock."""
    archive = "processing_history/ir_behavior_update_20261109"
    needed = [archive + "/" + name for name in
              ("volume_numbers", "volume_timestamp_start", "volume_timestamp_end")]
    if any(name not in h for name in needed):
        raise ValueError("Archived volume timestamps are absent; no rate is assumed.")
    if not np.array_equal(h[needed[0]][:], volumes):
        raise ValueError("Archived timestamps refer to a different volume axis.")
    start, end = np.asarray(h[needed[1]][:], float), np.asarray(h[needed[2]][:], float)
    if (not np.isfinite(start).all() or not np.isfinite(end).all()
            or np.any(end < start) or np.any(np.diff(end) <= 0)):
        raise ValueError("Invalid archived acquisition timestamps.")
    if not np.allclose(start[1:], end[:-1], rtol=0, atol=1e-6):
        raise ValueError("Volume intervals do not share recorded boundaries.")
    counter = np.asarray(h["raw/labjack/counter"][:, 0], float)
    clock = np.asarray(h["raw/labjack/timestamp"][:], float)
    if not np.isfinite(clock).all() or not np.isfinite(counter).all():
        raise ValueError("Invalid recorded LabJack clock.")
    # Packet ingestion order can differ from acquisition order. The frame
    # counter is the independent variable, not the HDF5 row number.
    order = np.argsort(counter, kind="stable")
    if np.any(np.diff(clock[order]) < 0):
        raise ValueError("Recorded clock contradicts acquisition frame order.")
    if np.ptp(counter) <= 0:
        raise ValueError("LabJack frame counter is constant.")
    fit = np.polyfit(counter, clock - clock[0], 1)
    if fit[0] <= 0:
        raise ValueError("Acquisition frame period must be positive.")
    predicted_clock = clock[0] + np.polyval(fit, counter)
    fit_error = float(np.max(abs(clock - predicted_clock)))
    frames = np.asarray(h["aligned/labjack_frame_last"][:], float)
    error = abs(end - (clock[0] + np.polyval(fit, frames)))
    supported_error = float(np.max(error[supported]))
    if max(fit_error, supported_error) > 2e-5:
        raise ValueError("Archived volume-end times fail the independent clock check.")
    return end - end[0], dict(
        source=archive + "/volume_timestamp_end",
        independent_clock="/raw/labjack/timestamp vs /raw/labjack/counter[:,0]",
        raw_neuron_timestamps_usable=False,
        raw_clock_packet_order_backsteps=int(np.sum(np.diff(clock) < 0)),
        acquisition_clock_fit_max_error_seconds=fit_error,
        supported_volume_end_max_error_seconds=supported_error,
        all_volume_end_max_error_seconds=float(error.max()),
        unsupported_volume_end_outliers=np.flatnonzero(
            (~supported) & (error > 2e-5)).tolist(),
        relative_time_origin_epoch_seconds=float(end[0]),
        supported_interval_median_seconds=float(np.median(np.diff(end[supported]))),
        timestamp_is_volume_end=True, seconds_are_fabricated=False,
    )
