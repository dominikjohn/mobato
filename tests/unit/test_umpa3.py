"""The umpa3 backend: frames handed over as 16-bit TIFFs, the program run,
its ux/uy/T read back and cropped. A stand-in program checks the inputs."""

from __future__ import annotations

import stat
import sys
import textwrap

import numpy as np
import pytest

from mobato.retrieval import create_backend, get_backend_class
from mobato.retrieval.builtin import umpa3

STEPS, HEIGHT, WIDTH = 4, 40, 60

FAKE = textwrap.dedent('''\
    import re, sys
    from pathlib import Path
    import numpy as np, tifffile
    text = Path(sys.argv[1]).read_text()
    get = lambda key: re.search(key + r' = "?([^";]+)"?;', text).group(1)
    work, out = Path(get("in_path")), Path(get("out_path"))
    if "FAIL" in text:
        print("ERROR: something went wrong on the GPU"); sys.exit(1)
    steps = len(list(work.glob("ref_*.tiff")))
    sam = np.stack([tifffile.imread(work / f"sam_{k:03d}_0000.tiff") for k in range(steps)])
    ref = np.stack([tifffile.imread(work / f"ref_{k:03d}.tiff") for k in range(steps)])
    assert sam.dtype == np.uint16 and ref.dtype == np.uint16, (sam.dtype, ref.dtype)
    t = sam.astype(float).sum(0) / ref.astype(float).sum(0)
    for k, image in enumerate((np.full(t.shape, 1.5), np.full(t.shape, -0.5), t)):
        tifffile.imwrite(out / f"img_0000_{k}.tiff", image.astype(np.float32))
    print("Nw", get("Nw"), "max_shift", get("max_shift"))
''')


@pytest.fixture
def binary(tmp_path, monkeypatch):
    path = tmp_path / "umpa3"
    path.write_text(f"#!{sys.executable}\n" + FAKE)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv(umpa3.BINARY_ENV, str(path))
    return path


def _stacks(transmission=0.6):
    rng = np.random.default_rng(0)
    reference = 900 + 300 * rng.random((STEPS, HEIGHT, WIDTH))
    return reference * transmission, reference


def test_umpa3_is_registered_as_a_gpu_backend_without_darkfield():
    cls = get_backend_class("umpa3")
    assert cls.gpu is True
    assert cls.signals == ("dx", "dy", "T")


def test_the_program_gets_16_bit_frames_and_its_output_is_cropped(binary):
    sample, reference = _stacks(0.6)
    signals = create_backend("umpa3")(sample, reference, window=3)
    margin = 1 + 2 + 1              # Nw + max_shift + 1
    shape = (HEIGHT - 2 * margin, WIDTH - 2 * margin)
    assert {k: v.shape for k, v in signals.items()} == {
        "dx": shape, "dy": shape, "T": shape}
    assert np.allclose(signals["dx"], 1.5) and np.allclose(signals["dy"], -0.5)
    # One scale for both stacks, so the transmission survives the conversion.
    assert np.allclose(signals["T"], 0.6, atol=2e-3)


def test_a_failing_run_reports_the_programs_output(binary, monkeypatch):
    original = umpa3.config_text
    # The stand-in fails when the config carries this marker.
    monkeypatch.setattr(umpa3, "config_text",
                        lambda **kwargs: original(**kwargs) + "# FAIL\n")
    sample, reference = _stacks()
    with pytest.raises(RuntimeError, match="something went wrong on the GPU"):
        create_backend("umpa3")(sample, reference, window=3)


def test_a_missing_program_says_how_to_provide_it(monkeypatch):
    monkeypatch.setenv(umpa3.BINARY_ENV, "/nonexistent/umpa3")
    sample, reference = _stacks()
    with pytest.raises(FileNotFoundError, match="MOBATO_UMPA3"):
        create_backend("umpa3")(sample, reference, window=3)


def test_unknown_parameters_and_stepping_are_refused(binary):
    sample, reference = _stacks()
    backend = create_backend("umpa3")
    with pytest.raises(ValueError, match="unknown umpa3 parameter"):
        backend(sample, reference, window=3, Nw_width=2.0)
    with pytest.raises(ValueError, match="step must be 1"):
        backend(sample, reference, window=3, step=2)


def test_the_config_names_the_frames_and_the_options():
    text = umpa3.config_text(steps=16, height=1651, width=5320, nw=1,
                             options={**umpa3._DEFAULTS, "ddc": True},
                             work=__import__("pathlib").Path("/tmp/w"))
    assert 'pattern = "ref_%03d.tiff"; idx_diffx = 0; diffx = [0, 15];' in text
    assert "idx_angle = 1; angles = [0, 0, 1];" in text
    assert "do_ddc = true" in text and "do_sdc = false" in text
    assert 'out_path = "/tmp/w/out";' in text


def test_scaling_keeps_the_ratio_between_sample_and_reference():
    sample, reference = _stacks(0.25)
    sam16, ref16 = umpa3.to_uint16(sample, reference)
    assert sam16.dtype == np.uint16 and ref16.max() <= 65535
    ratio = sam16.astype(float).sum() / ref16.astype(float).sum()
    assert abs(ratio - 0.25) < 1e-3


def test_retrieval_with_umpa3_is_submitted_to_the_gpu_partition():
    from mobato.gui import workflow
    geometry = workflow.ScanGeometry(n_projections=500, n_flat_groups=16)
    gpu = workflow.stage_job("retrieve", geometry, backend="umpa3")
    assert gpu.gpu and gpu.array == "1-8" and gpu.time == "0-08:00:00"
    assert workflow.stage_job("retrieve", geometry, backend="umpa").array == "1-100"
    assert not workflow.stage_job("retrieve", geometry, backend="umpa").gpu
    assert not workflow.stage_job("retrieve", geometry).gpu


def test_a_missing_program_stops_retrieval_before_any_projection(monkeypatch):
    monkeypatch.setenv(umpa3.BINARY_ENV, "/nonexistent/umpa3")
    with pytest.raises(FileNotFoundError, match="docs/INSTALL.md"):
        create_backend("umpa3").check()


def test_the_gui_looks_in_the_job_environment(tmp_path, monkeypatch):
    from mobato.config import RetrievalConfig, RunConfig, ScanConfig
    from mobato.gui import workflow

    monkeypatch.delenv(umpa3.BINARY_ENV, raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    config = RunConfig(scan=ScanConfig(loader="desy_dpc", path=tmp_path, name="s"),
                       retrieval=RetrievalConfig(backend="umpa3", darkfield=False))
    facts = workflow.ScanFacts(name="s", loader="desy_dpc", beamtime=tmp_path,
                               config_path=tmp_path / "mobato.yaml", config=config,
                               geometry=workflow.ScanGeometry())
    environment = tmp_path / "env"
    settings = workflow.ClusterSettings(environment=str(environment))
    assert "not found" in workflow.missing_program(facts, settings)
    program = environment / "bin" / "umpa3"
    program.parent.mkdir(parents=True)
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    assert workflow.missing_program(facts, settings) is None
    mist = workflow.dataclasses.replace(facts, config=config.replace(
        retrieval=RetrievalConfig(backend="mist_devolving")))
    assert workflow.missing_program(mist, settings) is None


def test_backends_say_what_the_job_environment_lacks(tmp_path, monkeypatch):
    from mobato.gui import workflow
    monkeypatch.delenv(umpa3.BINARY_ENV, raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    environment = tmp_path / "env"
    assert "not in" in workflow.backend_missing("umpa3", str(environment))
    (environment / "bin").mkdir(parents=True)
    program = environment / "bin" / "umpa3"
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    assert workflow.backend_missing("umpa3", str(environment)) is None
    assert "UMPA package" in workflow.backend_missing("umpa", str(environment))
    site = environment / "lib" / "python3.11" / "site-packages" / "UMPA"
    site.mkdir(parents=True)
    assert workflow.backend_missing("umpa", str(environment)) is None
    assert workflow.backend_missing("mist_devolving", str(environment)) is None


def test_the_install_job_runs_the_steps_on_a_gpu_node(tmp_path):
    from mobato.gui import workflow
    from mobato.gui.install_dialog import pasteable
    settings = workflow.ClusterSettings(environment="/opt/env", log_dir=str(tmp_path))
    scripts = []
    job, log = workflow.submit_install(
        "umpa3", settings, submit=lambda path, dependency=None: scripts.append(path) or "77")
    text = scripts[0].read_text()
    assert job == "77" and log == tmp_path / "install_umpa3-mobato-77_1.out"
    assert "#SBATCH --partition allgpu" in text and "PREFIX=/opt/env" in text
    assert "cuda-version=$CUDA" in text and "cp umpa3" in text
    block = pasteable("echo hi\n")
    assert block.startswith("bash -euo pipefail <<'MOBATO_INSTALL'\n")
    assert block.endswith("echo hi\nMOBATO_INSTALL\n")
