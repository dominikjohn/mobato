"""Every-metric scores of sweep previews, and job timing from sacct."""

import datetime as dt

import numpy as np

from mobato.execution.timing import duration, parse_timings
from mobato.pipeline.autofocus import (METRICS, all_scores, peaks,
                                       read_metrics, write_metrics)


def test_all_scores_has_every_metric():
    image = np.random.default_rng(0).normal(size=(32, 32))
    scores = all_scores(image)
    assert set(scores) == set(METRICS)
    assert {"entropy", "l2", "iso-gradient", "laplacian"} <= set(scores)
    assert all(np.isfinite(v) for v in scores.values())


def test_metrics_round_trip_and_peaks(tmp_path):
    for value in (-2.0, 0.0, 2.0):
        write_metrics(tmp_path, value, {"a": -value ** 2, "b": value})
    # A value scored again: the later line wins.
    write_metrics(tmp_path, 2.0, {"a": -4.0, "b": 3.0})
    metrics = read_metrics(tmp_path)
    assert sorted(metrics) == [-2.0, 0.0, 2.0]
    assert metrics[2.0]["b"] == 3.0
    found = peaks(metrics)
    assert abs(found["a"]) < 1e-9
    assert found["b"] == 2.0


def test_read_metrics_without_file(tmp_path):
    assert read_metrics(tmp_path) == {}


SACCT = """\
701_0|COMPLETED|2026-11-04T10:00:00|2026-11-04T10:05:00|2026-11-04T10:15:00|600
701_1|COMPLETED|2026-11-04T10:00:00|2026-11-04T10:06:00|2026-11-04T10:20:00|840
702_[2-4]|PENDING|2026-11-04T10:00:00|Unknown|Unknown|0
702_0|RUNNING|2026-11-04T10:00:00|2026-11-04T10:30:00|Unknown|300
703|COMPLETED|2026-11-04T09:00:00|2026-11-04T09:00:10|2026-11-04T09:01:10|60
""".splitlines()


def test_parse_timings():
    found = parse_timings(SACCT)
    done = found["701"]
    assert done.tasks == 2 and done.finished
    assert done.queued_s == 300
    assert done.wall_s() == 15 * 60
    assert done.median_task_s == 720 and done.max_task_s == 840
    assert done.total_task_s == 1440

    open_job = found["702"]
    assert open_job.tasks == 4 and not open_job.finished
    assert open_job.states == {"PENDING": 3, "RUNNING": 1}
    assert open_job.wall_s(dt.datetime(2026, 11, 4, 10, 40)) == 600

    assert found["703"].queued_s == 10


def test_duration():
    assert duration(None) == ""
    assert duration(38) == "38 s"
    assert duration(252) == "4 min 12 s"
    assert duration(7500) == "2 h 05 min"


def test_step_timings_orders_steps(tmp_path):
    from mobato.gui import workflow

    facts = workflow.ScanFacts(
        name="s", loader="desy", beamtime=tmp_path,
        config_path=tmp_path / "mobato.yaml",
        jobs={"reconstruct": workflow.JobRecord("702"),
              "retrieve": workflow.JobRecord("701"),
              "stitch_offset": workflow.JobRecord("703")})
    timings = workflow.step_timings(facts, shell=lambda command: SACCT)
    assert [t.step for t in timings] == ["retrieve", "reconstruct",
                                        "stitch_offset"]
    assert timings[2].label == "Stitch-offset sweep"
    assert timings[0].timing.finished


def test_timing_rows_and_plot(qt_offscreen=None):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    from mobato.gui import workflow
    from mobato.gui.metric_plot import MetricPlot, nice_ticks
    from mobato.gui.timing_dialog import overall, rows

    timings = [workflow.StepTiming("retrieve", "Retrieval", "701",
                                   parse_timings(SACCT)["701"]),
               workflow.StepTiming("focus", "Axis search", "9", None)]
    text = rows(timings)
    assert text[0][4] == "5 min 00 s" and text[0][5] == "15 min 00 s"
    assert "no record" in text[1][5]
    assert "First submission to last end: 20 min 00 s" in overall(timings)

    assert nice_ticks(-40, 40) == [-40, -20, 0, 20, 40]
    app = QApplication.instance() or QApplication([])
    plot = MetricPlot()
    plot.resize(600, 220)
    plot.set_data({v: {"entropy": -v * v, "l2": v} for v in (-2.0, 0.0, 2.0)},
                  {"entropy": 0.0, "l2": 2.0}, "entropy")
    plot.set_selected(0.0)
    assert not plot.grab().isNull()
    assert app is not None
