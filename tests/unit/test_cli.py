"""The command line, over the same config objects as every other frontend."""

from __future__ import annotations

from pathlib import Path

import pytest

from mobato.cli.__main__ import _literal, _parse_indices, _parse_options, main
from mobato.logging import NOISY_LIBRARIES, setup_logging


def test_loaders_lists_the_desy_loader(capsys):
    assert main(["loaders"]) == 0
    assert "desy_dpc" in capsys.readouterr().out


def test_backends_lists_both_umpa_variants(capsys):
    assert main(["backends"]) == 0
    out = capsys.readouterr().out
    assert "umpa" in out and "umpa_reference" in out


def test_backends_shows_the_signals(capsys):
    main(["backends"])
    assert "dx, dy, T, df, f" in capsys.readouterr().out


def test_verbosity_flags_work_after_the_subcommand(capsys):
    # argparse only allows these before it by default, but `mobato run x -v`
    # is what people type.
    assert main(["loaders", "-q"]) == 0
    assert main(["backends", "-v"]) == 0


def test_verbosity_survives_logging_already_being_configured(restore_log_levels):
    """`basicConfig` is a no-op once the root logger has a handler - under
    pytest, in a notebook, in anything that configured logging first - so the
    level has to be set directly or -v silently does nothing."""
    import logging

    logging.getLogger().addHandler(logging.NullHandler())
    setup_logging(1)
    assert logging.getLogger().level == logging.DEBUG


def test_chatty_libraries_are_held_back_at_v(restore_log_levels):
    """-v means "show me what mobato is doing". basicConfig sets the root
    logger, so without this it also means a dozen lines of h5py announcing
    type converters before the first line anyone asked for."""
    import logging

    setup_logging(1)
    assert logging.getLogger("mobato").getEffectiveLevel() == logging.DEBUG
    for name in NOISY_LIBRARIES:
        assert logging.getLogger(name).getEffectiveLevel() == logging.INFO


def test_vv_lifts_the_restriction(restore_log_levels):
    """For when the library really is the thing under suspicion."""
    import logging

    setup_logging(2)
    for name in NOISY_LIBRARIES:
        assert logging.getLogger(name).getEffectiveLevel() == logging.DEBUG


@pytest.fixture
def restore_log_levels():
    """setup_logging mutates global logger state; put it back."""
    import logging

    saved = {name: logging.getLogger(name).level for name in NOISY_LIBRARIES}
    root = logging.getLogger().level
    yield
    # setup_logging sets these globally, so pytest's own capture would
    # inherit whatever the last test asked for if they were not put back.
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)
    logging.getLogger().setLevel(root)


def test_validate_reports_an_incomplete_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("retrieval:\n  window: 3\n")
    assert main(["validate", str(config)]) == 1
    assert "INCOMPLETE" in capsys.readouterr().out


def test_validate_reports_an_invalid_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("retrieval:\n  window: 4\n")   # even window
    assert main(["validate", str(config)]) == 1
    assert "INVALID" in capsys.readouterr().out


def test_validate_accepts_a_complete_config(tmp_path, capsys):
    from mobato.config import BackgroundAreas, PrepConfig, RunConfig, ScanConfig, save_config
    config = RunConfig(
        scan=ScanConfig(loader="desy_dpc", name="s", path=tmp_path),
        prep=PrepConfig(background=BackgroundAreas(
            fov_mode="single", y=(0, 10), left_x=(0, 5), right_x=(-5, None))))
    path = save_config(config, tmp_path / "c.yaml")
    assert main(["validate", str(path)]) == 0
    out = capsys.readouterr().out
    assert "OK" in out and "umpa_w3" in out


def test_run_on_a_broken_config_exits_two(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("retrieval:\n  window: 4\n")
    assert main(["run", str(config)]) == 2


def test_unknown_loader_is_reported_without_a_traceback(tmp_path, capsys):
    assert main(["info", "nope", str(tmp_path), "scan"]) == 1
    assert "no loader named" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# argument parsing helpers
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text,expected", [
    ("true", True), ("False", False), ("none", None),
    ("3", 3), ("1.5", 1.5), ("kit", "kit"),
])
def test_literal_parsing(text, expected):
    assert _literal(text) == expected


def test_parse_options():
    assert _parse_options(["missing_ok=true", "steps=3"]) == {
        "missing_ok": True, "steps": 3}


def test_parse_options_rejects_a_bare_word():
    with pytest.raises(SystemExit):
        _parse_options(["missing_ok"])


def test_parse_indices_handles_ranges_and_singletons():
    assert _parse_indices("0,5,10-13") == [0, 5, 10, 11, 12, 13]


def test_parse_indices_defaults_to_everything():
    assert _parse_indices(None) is None
    assert _parse_indices("") is None


def test_submit_writes_a_script_without_submitting(tmp_path, capsys):
    from mobato.config import BackgroundAreas, PrepConfig, RunConfig, ScanConfig, save_config
    config = RunConfig(
        scan=ScanConfig(loader="desy_dpc", name="s", path=tmp_path),
        prep=PrepConfig(background=BackgroundAreas(
            fov_mode="single", y=(0, 10), left_x=(0, 5), right_x=(-5, None))))
    path = save_config(config, tmp_path / "c.yaml")

    assert main(["submit", str(path), "--dry-run", "--array", "1-4"]) == 0
    out = capsys.readouterr().out
    assert "not submitting" in out
    script = (tmp_path / "mobato_submit.sh").read_text()
    assert "#SBATCH --array    1-4" in script
    assert "mobato run" in script


def test_submit_refuses_an_incomplete_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("retrieval:\n  window: 3\n")
    assert main(["submit", str(config), "--dry-run"]) == 2
    assert "INCOMPLETE" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# config-set
# --------------------------------------------------------------------------- #

@pytest.fixture
def a_config(tmp_path):
    from mobato.config import RunConfig, ScanConfig, save_config

    path = tmp_path / "run.yaml"
    save_config(RunConfig(scan=ScanConfig(loader="desy_dpc", name="s",
                                          path=tmp_path)), path)
    return path


def test_a_range_is_written_as_a_bound_pair(a_config):
    from mobato.config import load_config

    assert main(["config-set", str(a_config), "prep.clip.y=350:1600",
                 "prep.clip.x=1800:4000"]) == 0
    clip = load_config(a_config).prep.clip
    assert clip.y == (350, 1600)
    assert clip.x == (1800, 4000)


def test_a_section_that_was_unset_is_created(a_config):
    """prep.clip is null until someone crops, so setting a key inside it has
    to be able to bring the section into being."""
    from mobato.config import load_config

    assert load_config(a_config).prep.clip is None
    main(["config-set", str(a_config), "prep.clip.y=0:10"])
    assert load_config(a_config).prep.clip.y == (0, 10)


def test_an_open_ended_range(a_config):
    from mobato.config import load_config

    main(["config-set", str(a_config), "prep.background.y=150:"])
    assert load_config(a_config).prep.background.y == (150, None)


def test_plain_values_keep_their_types(a_config):
    from mobato.config import load_config

    main(["config-set", str(a_config), "retrieval.window=5",
          "retrieval.darkfield=false", "retrieval.subdir=umpa_w5_crop"])
    retrieval = load_config(a_config).retrieval
    assert retrieval.window == 5
    assert retrieval.darkfield is False
    assert retrieval.subdir == "umpa_w5_crop"


def test_null_clears_a_section(a_config):
    from mobato.config import load_config

    main(["config-set", str(a_config), "prep.clip.y=0:10"])
    main(["config-set", str(a_config), "prep.clip=null"])
    assert load_config(a_config).prep.clip is None


def test_an_impossible_value_is_refused_and_nothing_is_written(a_config, capsys):
    """config-set refuses invalid values, e.g. an inverted range."""
    before = a_config.read_text()
    assert main(["config-set", str(a_config), "prep.clip.y=1600:350"]) == 2
    assert "INVALID" in capsys.readouterr().err
    assert a_config.read_text() == before


def test_a_misspelled_key_is_refused(a_config, capsys):
    assert main(["config-set", str(a_config), "prep.n_componets=3"]) == 2
    assert "unknown key" in capsys.readouterr().err


def test_dry_run_writes_nothing(a_config, capsys):
    before = a_config.read_text()
    assert main(["config-set", str(a_config), "retrieval.window=7",
                 "--dry-run"]) == 0
    assert a_config.read_text() == before
    assert "nothing written" in capsys.readouterr().out


def test_validate_prints_the_crop(a_config, capsys):
    main(["config-set", str(a_config), "prep.clip.y=350:1600",
          "prep.clip.x=1800:4000", "prep.background.left_x=0:400",
          "prep.background.right_x=1900:2200", "prep.background.y=150:1250"])
    capsys.readouterr()

    assert main(["validate", str(a_config)]) == 0
    out = capsys.readouterr().out
    assert "crop       [350:1600, 1800:4000]" in out
    # The background areas are labelled as indexing the cropped frame.
    assert "cropped" in out


def test_validate_says_when_there_is_no_crop(a_config, capsys):
    main(["config-set", str(a_config), "prep.background.left_x=0:10",
          "prep.background.right_x=-10:"])
    capsys.readouterr()

    main(["validate", str(a_config)])
    out = capsys.readouterr().out
    assert "crop       none" in out
    assert "cropped" not in out


def test_validate_reports_the_real_component_count(a_config, capsys):
    """15 per block with a before/after split is 30 frames per step - which is
    the memory, and is not what the config appears to say."""
    main(["config-set", str(a_config), "prep.n_components=15",
          "prep.background.left_x=0:10", "prep.background.right_x=-10:"])
    capsys.readouterr()

    main(["validate", str(a_config)])
    assert "15 per block x 2 = 30 components per step" in capsys.readouterr().out


def test_a_parameter_set_can_be_emptied(a_config):
    """Switching integrator leaves the previous one's parameters behind, and
    the new one refuses parameters it does not know - correctly, but that
    makes clearing them something you have to be able to say."""
    from mobato.config import load_config

    main(["config-set", str(a_config), "post.params.background_weight=0.05"])
    assert load_config(a_config).post.params == {"background_weight": 0.05}

    main(["config-set", str(a_config), "post.params={}"])
    assert load_config(a_config).post.params == {}


def test_json_values_are_accepted(a_config):
    from mobato.config import load_config

    main(["config-set", str(a_config),
          'post.params={"robust": true, "maxiter": 400}'])
    assert load_config(a_config).post.params == {"robust": True, "maxiter": 400}


def test_setup_logging_is_importable_from_the_package(restore_log_levels):
    """A notebook needs it, and importing it from the CLI module to get it
    would be an odd thing to ask of anyone."""
    import logging

    import mobato

    mobato.setup_logging()
    assert logging.getLogger("mobato").getEffectiveLevel() == logging.INFO


def test_subdir_is_only_for_reconstruct(a_config, capsys):
    """It moves where a volume is written, which only reconstruction does -
    the other stages write into the run's own directory by definition."""
    assert main(["run", str(a_config), "--stage", "retrieve",
                 "--subdir", "somewhere"]) == 2
    assert "--subdir applies to reconstruct" in capsys.readouterr().err


def test_focus_can_be_submitted(a_config, monkeypatch, capsys):
    """It reconstructs, so it needs a GPU like any other reconstruction - and
    a notebook must not be the only way to put it on one."""
    from mobato.execution import slurm

    seen = {}

    def fake(cmd):
        seen["cmd"] = cmd
        return ["Submitted batch job 99"]

    monkeypatch.setattr(slurm, "_shell", fake)
    # A submitted job needs a complete config, background areas included.
    assert main(["config-set", str(a_config), "prep.background.left_x=0:100",
                 "prep.background.right_x=900:1000"]) == 0
    assert main(["submit", str(a_config), "--command", "focus",
                 "--partition", "allgpu", "--constraint", "A100|V100",
                 "--extra", "--rows 0:4 --apply"]) == 0

    script = Path(seen["cmd"].split()[-1]).read_text()
    assert "mobato focus" in script
    assert "--rows 0:4 --apply" in script
    assert "#SBATCH --constraint A100|V100" in script
    assert "--stage" not in script.split("mobato focus")[1]


def test_channel_is_only_for_reconstruct(a_config, capsys):
    assert main(["run", str(a_config), "--stage", "retrieve",
                 "--channel", "df_pos"]) == 2
    assert "--channel applies to reconstruct" in capsys.readouterr().err


def test_config_init_like_keeps_every_setting_but_the_scan(tmp_path):
    from mobato.config import (BackgroundAreas, PrepConfig, RetrievalConfig,
                               RunConfig, ScanConfig, load_config, save_config)

    previous = RunConfig(
        scan=ScanConfig(loader="desy_interlaced", path=tmp_path / "raw",
                        name="old_scan", options={"period": 10, "flat_cycle": 2}),
        prep=PrepConfig(background=BackgroundAreas(
            fov_mode="single", y=(100, 2000), left_x=(50, 400),
            right_x=(4700, 5000))),
        retrieval=RetrievalConfig(backend="mist_devolving",
                                  params={"gamma": 2000, "regkr2": 2e-5}))
    save_config(previous, tmp_path / "old.yaml")

    out = tmp_path / "new.yaml"
    assert main(["config-init", "desy_interlaced", str(tmp_path / "raw"), "new_scan",
                 "--like", str(tmp_path / "old.yaml"), "-o", str(out)]) == 0
    new = load_config(out)
    assert new.scan.name == "new_scan"
    assert new.scan.options == {"period": 10, "flat_cycle": 2}
    assert new.prep.background == previous.prep.background
    assert new.retrieval == previous.retrieval


class _ChainLoader:
    n_projections = 400
    n_steps = 4
    n_flat_groups = 4
    frame_shape = (200, 300)


def test_chain_writes_the_applicable_stages_in_order(tmp_path, monkeypatch, capsys):
    import mobato.loaders
    from mobato.config import (PrepConfig, PostConfig, ReconConfig, RetrievalConfig,
                               RunConfig, ScanConfig, save_config)

    monkeypatch.setattr(mobato.loaders, "create_loader", lambda *a, **k: _ChainLoader())
    monkeypatch.setenv("CONDA_PREFIX", "/env/mobato")
    config = tmp_path / "processed" / "s" / "mobato.yaml"
    config.parent.mkdir(parents=True)
    save_config(RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw", name="s"),
        prep=PrepConfig(),                                   # no background yet
        retrieval=RetrievalConfig(backend="mist_devolving", params={"gamma": 2000}),
        post=PostConfig(integration=None),
        recon=ReconConfig(enabled=True, channel="phase")), config)

    assert main(["chain", str(config), "--dry-run"]) == 0
    out = capsys.readouterr().out
    written = sorted(p.name for p in config.parent.glob("chain_*.sh"))
    assert written == sorted(f"chain_{stage}_s.sh" for stage in
                             ("prepare", "background", "retrieve", "focus", "reconstruct"))
    assert "integrate" in out and "skipped" in out

    background = (config.parent / "chain_background_s.sh").read_text()
    assert "mobato background" in background and "--apply" in background
    focus = (config.parent / "chain_focus_s.sh").read_text()
    assert "--rows 100:104" in focus and "A100|H100" in focus
    prepare = (config.parent / "chain_prepare_s.sh").read_text()
    assert "--array    1-4" in prepare


def test_chain_skips_detection_when_the_areas_are_set(tmp_path, monkeypatch, capsys):
    import mobato.loaders
    from mobato.config import (BackgroundAreas, PrepConfig, RunConfig, ScanConfig,
                               save_config)

    monkeypatch.setattr(mobato.loaders, "create_loader", lambda *a, **k: _ChainLoader())
    monkeypatch.setenv("CONDA_PREFIX", "/env/mobato")
    config = tmp_path / "mobato.yaml"
    save_config(RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw", name="s"),
        prep=PrepConfig(background=BackgroundAreas(
            fov_mode="single", left_x=(10, 60), right_x=(240, 290)))), config)

    assert main(["chain", str(config), "--dry-run", "--stages",
                 "prepare,background,retrieve"]) == 0
    assert "background areas are already set" in capsys.readouterr().out
    assert not (tmp_path / "chain_background_s.sh").exists()
