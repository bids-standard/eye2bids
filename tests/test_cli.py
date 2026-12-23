from __future__ import annotations

import logging
from pathlib import Path

import pytest

from eye2bids._cli import cli, e2b_log
from eye2bids.edf2bids import _check_edf2asc_present

from .conftest import data_dir, edf_test_files


def root_dir() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).parent.parent


@pytest.mark.skipif(not _check_edf2asc_present(), reason="edf2asc missing")
@pytest.mark.parametrize("output_dir", [data_dir() / "output", None])
@pytest.mark.parametrize("use_relative_path", [False, True])
def test_edf_cli(use_relative_path, output_dir, eyelink_test_data_dir):
    metadata_file = data_dir() / "eyelink_metadata.yml"

    input_dir = eyelink_test_data_dir / "satf"
    input_file = edf_test_files(input_dir=input_dir)[0]

    if use_relative_path:
        input_file = input_file.relative_to(root_dir())
        metadata_file = metadata_file.relative_to(root_dir())

    command = [
        "eye2bids",
        "--input-files",
        str(input_file),
        *["--metadata-file", str(metadata_file)],
    ]
    if output_dir is not None:
        if use_relative_path:
            output_dir = output_dir.relative_to(root_dir())
        output_dir = str(output_dir)
        command.extend(["--output-dir", output_dir])

    cli(command)


@pytest.mark.skipif(not _check_edf2asc_present(), reason="edf2asc missing")
@pytest.mark.parametrize(
    "input_file", edf_test_files(input_dir=data_dir() / "osf" / "eyelink")
)
def test_all_edf_files(input_file):
    command = [
        "eye2bids",
        "--input-files",
        str(input_file),
        "--output-dir",
        str(data_dir() / "output"),
        "--force",
    ]
    cli(command)


def test_unknown_argument_is_rejected():
    with pytest.raises(SystemExit):
        cli(["eye2bids", "--input-files", "foo.edf", "--output_dir", "bar"])


@pytest.mark.parametrize(
    "verbosity, level", [(0, "ERROR"), (1, "WARNING"), (2, "INFO"), (3, "DEBUG")]
)
def test_verbosity(monkeypatch, verbosity, level):
    monkeypatch.setattr("eye2bids._cli.edf2bids", lambda **_: None)
    initial_level = e2b_log.level
    try:
        cli(["eye2bids", "--input-files", "foo.edf", "--verbosity", str(verbosity)])
        assert e2b_log.level == getattr(logging, level)
    finally:
        e2b_log.setLevel(initial_level)
