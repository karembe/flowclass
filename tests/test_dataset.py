"""Check that the private dataset is present when the owner requires it."""

import os
import zipfile

import pytest

from flowclass import config


@pytest.mark.skipif(os.environ.get("FLOWCLASS_REQUIRE_DATA") != "1", reason="FLOWCLASS_REQUIRE_DATA is not set to 1")
def test_dataset_zip_is_present_and_readable():
    """DATASET.zip exists and its central directory can be read without extracting anything."""
    assert config.DATASET_ZIP.exists()
    with zipfile.ZipFile(config.DATASET_ZIP) as archive:
        assert len(archive.namelist()) > 0
