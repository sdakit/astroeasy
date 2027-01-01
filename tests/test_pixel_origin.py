"""Detections and matched stars count pixels from 0; astrometry.net counts from 1."""

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from astroeasy import Detection, WCSResult
from astroeasy.dotnet.runner import _read_matched_stars, _write_sources_fits


def test_detections_are_written_the_way_astrometry_net_counts(tmp_path):
    path = tmp_path / "sources.fits"
    _write_sources_fits([Detection(x=0.0, y=10.25, flux=1.0), Detection(x=99.5, y=3.0)], path)
    with fits.open(path) as hdul:
        table = hdul[1].data
        np.testing.assert_allclose(table["X"], [1.0, 100.5])
        np.testing.assert_allclose(table["Y"], [11.25, 4.0])


def test_a_star_on_a_detection_gets_the_place_of_that_detection(tmp_path):
    """A solution fitted to the places as written gives matched stars at the places handed in."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.crpix = [512.5, 400.5]
    wcs.wcs.cd = [[-1e-3, 0.0], [0.0, 1e-3]]

    _write_sources_fits([Detection(x=300.0, y=200.0, flux=1.0)], tmp_path / "sources.fits")
    with fits.open(tmp_path / "sources.fits") as hdul:
        ra, dec = wcs.all_pix2world(hdul[1].data["X"], hdul[1].data["Y"], 1)
    Table({"RA": ra, "DEC": dec}).write(tmp_path / "sources.rdls", format="fits")

    header = dict(wcs.to_header(), IMAGEW=1024, IMAGEH=800)
    (star,) = _read_matched_stars(tmp_path, WCSResult.from_fits_header(header))
    np.testing.assert_allclose([star.x, star.y], [300.0, 200.0], atol=1e-3)
