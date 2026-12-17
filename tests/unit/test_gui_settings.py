"""The config fields the GUI edits."""

from __future__ import annotations

import pytest

from mobato.config import ConfigError, RunConfig, ScanConfig
from mobato.gui import settings
from mobato.gui.settings import SETTINGS


def _config(tmp_path):
    return RunConfig(scan=ScanConfig(loader="desy_dpc", path=tmp_path,
                                     name="s"))


def test_every_setting_names_a_config_field(tmp_path):
    data = _config(tmp_path).to_dict()
    for setting in SETTINGS:
        assert setting.kind in settings.KINDS
        node = data
        for part in setting.key.split(".")[:-1]:
            node = node[part]
        assert setting.key.split(".")[-1] in node, setting.key


def test_integration_offers_both_methods_and_none():
    [setting] = [s for s in SETTINGS if s.key == "post.integration"]
    values = [value for value, _ in setting.options()]
    assert "fourier" in values and "least_squares" in values and None in values


def test_apply_changes_and_validates(tmp_path):
    config = _config(tmp_path)
    updated = settings.apply(config, {"post.integration": "least_squares",
                                      "geometry.energy_ev": 37500.0,
                                      "prep.background.left_x": [20, 300]})
    assert updated.post.integration == "least_squares"
    assert updated.geometry.energy_ev == 37500.0
    assert tuple(updated.prep.background.left_x) == (20, 300)
    with pytest.raises(ConfigError):
        settings.apply(config, {"post.ramp_order": -1})


def test_values_and_changed(tmp_path):
    config = _config(tmp_path)
    before = settings.values(config)
    assert before["post.integration"] == "fourier"
    after = dict(before, **{"recon.binning": 2})
    assert settings.changed(before, after) == {"recon.binning": 2}


def test_bounds_round_trip():
    assert settings.parse_bound("20:300") == [20, 300]
    assert settings.parse_bound("-300:") == [-300, None]
    assert settings.parse_bound("") is None
    assert settings.format_bound([None, -20]) == ":-20"
    with pytest.raises(ValueError):
        settings.parse_bound("300")


def test_sections_keep_their_order():
    names = settings.sections()
    assert names[0] == "Retrieval" and "Integration" in names


def test_the_executor_can_be_chosen(tmp_path):
    updated = settings.apply(_config(tmp_path), {"execution.executor": "process",
                                                 "execution.workers": 8})
    assert updated.execution.executor == "process"
    assert updated.execution.workers == 8


def test_the_beam_current_correction_can_be_switched_off(tmp_path):
    updated = settings.apply(_config(tmp_path),
                             {"prep.beam_current_correction": False})
    assert updated.prep.beam_current_correction is False


def test_a_backend_without_darkfield_gets_it_switched_off():
    from mobato.config import RetrievalConfig, RunConfig, ScanConfig
    from pathlib import Path
    config = RunConfig(scan=ScanConfig(loader="desy_dpc", path=Path("/raw"), name="s"),
                       retrieval=RetrievalConfig(backend="umpa", darkfield=True))
    assert settings.has_darkfield("umpa") and not settings.has_darkfield("umpa3")
    kept = settings.apply(config, {"retrieval.window": 5})
    assert kept.retrieval.darkfield is True
    switched = settings.apply(config, {"retrieval.backend": "umpa3"})
    assert switched.retrieval.darkfield is False
    # Even asked for explicitly.
    asked = settings.apply(config, {"retrieval.backend": "umpa3",
                                    "retrieval.darkfield": True})
    assert asked.retrieval.darkfield is False


def test_backends_are_listed_by_label_without_the_reference_umpa():
    backend = next(s for s in SETTINGS if s.key == "retrieval.backend")
    options = dict(backend.options())
    assert options["umpa"] == "UMPA" and options["umpa3"] == "UMPA3 (GPU)"
    assert "umpa_reference" not in options
    assert list(options)[:2] == ["umpa", "umpa3"]
    assert settings.choice_label("retrieval.backend", "umpa_reference") == \
        "UMPA reference (pure Python, slow)"
