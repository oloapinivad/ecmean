"""Unit tests for the helper functions of ecmean.libs.support."""

import numpy as np
import pytest
import xarray as xr

from ecmean.libs.interpolators import cdo_available, cdo_method, mask_coincident_cells, mask_invalid_cells
from ecmean.libs.support import Supporter, check_file_exist, identify_grid, valid_coords

# interpolation tools to test, CDO only when a recent enough executable is available
TOOLS = ["ESMF", pytest.param("CDO", marks=pytest.mark.skipif(not cdo_available(), reason="CDO >= 2.6.2 not available"))]


def _regular_field(lat):
    return xr.DataArray(np.zeros((len(lat), 4)), coords={"lat": lat, "lon": np.arange(4.0)}, dims=["lat", "lon"], name="area")


def test_identify_grid_lonlat_float_spacing():
    """A regular grid whose float32 spacings differ by rounding is still lonlat."""
    lat = np.linspace(-89.5, 89.5, 180, dtype=np.float32)
    assert identify_grid(_regular_field(lat)) == "lonlat"


def test_identify_grid_gaussian():
    lat = np.polynomial.legendre.leggauss(8)[0] * 90.0
    assert identify_grid(_regular_field(lat)) == "gaussian"


def test_identify_grid_curvilinear_checks_lat():
    """2D lon with 1D lat must not be flagged as curvilinear."""
    lon2d = np.zeros((3, 4))
    xfield = xr.DataArray(
        np.zeros((3, 4)),
        coords={"lon": (("y", "x"), lon2d), "lat": ("x", np.arange(4.0))},
        dims=["y", "x"],
    )
    assert identify_grid(xfield) != "curvilinear"

    xfield = xfield.assign_coords(lat=(("y", "x"), lon2d))
    assert identify_grid(xfield) == "curvilinear"


@pytest.mark.parametrize("file", [None, ""])
def test_check_file_exist_undefined(file):
    with pytest.raises(KeyError, match="not defined"):
        check_file_exist(file)


def test_check_file_exist_no_match(tmp_path):
    with pytest.raises(KeyError, match="cannot be found"):
        check_file_exist(str(tmp_path / "missing*.nc"))


def test_check_file_exist_found(tmp_path):
    target = tmp_path / "mask.nc"
    target.write_text("")
    assert check_file_exist(str(tmp_path / "ma*.nc")) == str(target)


@pytest.mark.parametrize(
    "gridtype,method", [("lonlat", "bil"), ("gaussian", "bil"), ("curvilinear", "bil"), ("unstructured", "nn")]
)
def test_cdo_method(gridtype, method):
    """Bilinear everywhere but on unstructured grids, as ESMF."""
    assert cdo_method(gridtype) == method


@pytest.mark.parametrize("gridtype", ["lonlat", "curvilinear", "unstructured"])
def test_cdo_method_placeholders(gridtype):
    """Nearest neighbour on grids with placeholder cells, as ESMF."""
    assert cdo_method(gridtype, placeholders=True) == "nn"


@pytest.mark.parametrize("tool", TOOLS)
def test_supporter_omip_without_masks(tool):
    """OMIP: ocean grid only, no atmospheric files and no ocean mask, with remapping."""
    lon, lat = np.arange(0.5, 360, 10.0), np.arange(-85, 90, 10.0)
    targetgrid = xr.Dataset(
        {"tas": (("lat", "lon"), np.zeros((len(lat), len(lon))))},
        coords={"lon": lon, "lat": lat},
    )
    atmdict = {"maskfile": "", "gridfile": "", "areafile": ""}
    ocedict = {"maskfile": "", "gridfile": "", "areafile": "tests/data/omip/domain_cfg.nc"}

    support = Supporter(
        {"atm": "oifs", "oce": "nemo"}, atmdict, ocedict, areas=False, remap=True, targetgrid=targetgrid, tool=tool
    )

    assert support.atmmask is None
    assert support.atmarea is None
    assert support.ocemask is None
    assert support.oceinterpolator is not None


def test_mask_coincident_cells():
    """Cells sharing their coordinates with many others (placeholders outside the domain) are masked,
    the few duplicates of tripolar folds are not, regular grids are untouched."""
    lon2d, lat2d = np.meshgrid(np.arange(0.5, 360, 10.0), np.arange(-85.0, 90, 10.0))
    lat2d[-1] = lat2d[-2]  # fold: the last row duplicates the previous one
    lon2d[:5, :10], lat2d[:5, :10] = -1.0, -1.0  # placeholder block outside the domain
    grid = xr.Dataset(
        {"tos": (("y", "x"), np.ones(lon2d.shape))}, coords={"lon": (("y", "x"), lon2d), "lat": (("y", "x"), lat2d)}
    )

    masked = mask_coincident_cells(grid)
    assert int((~masked["mask"]).sum()) == 50
    assert bool(masked["mask"][-1].all())

    regular = xr.Dataset({"tos": (("lat", "lon"), np.ones((18, 36)))}, coords={"lon": lon2d[0], "lat": lat2d[:, 0]})
    assert "mask" not in mask_coincident_cells(regular)


def test_supporter_without_atm_mask(tmp_path):
    """An atmospheric grid without land-sea mask provides areas and no mask, without failing."""
    gridfile = tmp_path / "grid.nc"
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.arange(0.5, 360.0, 1.0)
    xr.Dataset({"tas": (("lat", "lon"), np.zeros((len(lat), len(lon))))}, coords={"lon": lon, "lat": lat}).to_netcdf(gridfile)
    atmdict = {"maskfile": "", "gridfile": str(gridfile), "areafile": ""}
    ocedict = {"maskfile": "", "gridfile": "", "areafile": ""}

    support = Supporter({"atm": "cmoratm", "oce": "cmoroce"}, atmdict, ocedict, areas=True, remap=False)

    assert support.atmmask is None
    assert support.atmarea is not None


def test_supporter_gridfile_from_data_file(tmp_path):
    """A data file with a time axis can be used as gridfile: only its first time step is loaded."""
    gridfile = tmp_path / "tas.nc"
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.arange(0.5, 360.0, 1.0)
    time = np.array(["1990-01-15", "1990-02-15", "1990-03-15"], dtype="datetime64[ns]")
    xr.Dataset(
        {"tas": (("time", "lat", "lon"), np.zeros((len(time), len(lat), len(lon))))},
        coords={"time": time, "lon": lon, "lat": lat},
    ).to_netcdf(gridfile)
    atmdict = {"maskfile": "", "gridfile": str(gridfile), "areafile": ""}
    ocedict = {"maskfile": "", "gridfile": "", "areafile": ""}

    support = Supporter({"atm": "cmoratm", "oce": "cmoroce"}, atmdict, ocedict, areas=True, remap=False)

    assert "time" not in support.atmfield.dims
    assert support.atmarea.dims == ("lat", "lon")


@pytest.mark.parametrize("tool", TOOLS)
def test_supporter_interp_staggered_grid(tmp_path, tool):
    """A field on a grid other than the inifiles one (e.g. UKESM v-points) gets its own interpolation weights."""
    gridfile = tmp_path / "grid.nc"
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.arange(0.5, 360.0, 1.0)
    xr.Dataset({"tas": (("lat", "lon"), np.zeros((len(lat), len(lon))))}, coords={"lon": lon, "lat": lat}).to_netcdf(gridfile)
    atmdict = {"maskfile": "", "gridfile": str(gridfile), "areafile": ""}
    ocedict = {"maskfile": "", "gridfile": "", "areafile": ""}
    tlat, tlon = np.arange(-89.0, 90.0, 2.0), np.arange(1.0, 360.0, 2.0)
    targetgrid = xr.Dataset({"tas": (("lat", "lon"), np.zeros((len(tlat), len(tlon))))}, coords={"lon": tlon, "lat": tlat})

    support = Supporter(
        {"atm": "cmoratm", "oce": "cmoroce"}, atmdict, ocedict, areas=False, remap=True, targetgrid=targetgrid, tool=tool
    )

    # field on the inifiles grid: default weights
    tas = xr.DataArray(np.ones((len(lat), len(lon))), coords={"lat": lat, "lon": lon}, dims=["lat", "lon"], name="tas")
    assert support.get_interp(tas, "atm") is support.atminterpolator

    # staggered 3D field, poles included: new weights giving a valid interpolation
    vlat = np.linspace(-90.0, 90.0, 181)
    plev = [85000.0, 50000.0]
    va = xr.DataArray(
        np.ones((len(plev), len(vlat), len(lon))), coords={"plev": plev, "lat": vlat, "lon": lon}, dims=["plev", "lat", "lon"]
    ).rename("va")
    interpolator = support.get_interp(va, "atm")
    assert interpolator.fix is None and interpolator is not support.atminterpolator
    final = interpolator.interpolate(va)
    assert final.shape == (len(plev), len(tlat), len(tlon))
    assert np.allclose(final, 1.0)

    # same shape but longitudes shifted by half a cell (e.g. u-points): new weights as well
    ua = tas.assign_coords(lon=lon - 0.5).rename("ua")
    assert support.get_interp(ua, "atm") is not support.atminterpolator


def test_supporter_interp_invalid_coords(tmp_path):
    """Weights are never built from invalid field coordinates (fill values): a field with the inifiles shape
    falls back to the default weights, an atmospheric field of another shape raises."""
    gridfile = tmp_path / "grid.nc"
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.arange(0.5, 360.0, 1.0)
    xr.Dataset({"tas": (("lat", "lon"), np.zeros((len(lat), len(lon))))}, coords={"lon": lon, "lat": lat}).to_netcdf(gridfile)
    atmdict = {"maskfile": "", "gridfile": str(gridfile), "areafile": ""}
    ocedict = {"maskfile": "", "gridfile": "", "areafile": ""}
    tlat, tlon = np.arange(-89.0, 90.0, 2.0), np.arange(1.0, 360.0, 2.0)
    targetgrid = xr.Dataset({"tas": (("lat", "lon"), np.zeros((len(tlat), len(tlon))))}, coords={"lon": tlon, "lat": tlat})

    support = Supporter({"atm": "cmoratm", "oce": "cmoroce"}, atmdict, ocedict, areas=False, remap=True, targetgrid=targetgrid)

    # same shape, longitudes partly filled with -1e30 (e.g. HadGEM3-GC31-HH siconc): default weights
    badlon = lon.copy()
    badlon[100:] = -1e30
    sic = xr.DataArray(np.ones((len(lat), len(lon))), coords={"lat": lat, "lon": badlon}, dims=["lat", "lon"], name="siconc")
    assert support.get_interp(sic, "atm") is support.atminterpolator

    # latitudes out of range on a different shape (e.g. CMCC-CM2-VHR4 siconc with 1e20): error
    badlat = np.linspace(-89.0, 89.0, 90)
    badlat[-1] = 1e20
    sic = xr.DataArray(
        np.ones((len(badlat), len(lon))), coords={"lat": badlat, "lon": lon}, dims=["lat", "lon"], name="siconc"
    )
    with pytest.raises(ValueError, match="invalid lon/lat"):
        support.get_interp(sic, "atm")


def _curvilinear_field(name, fill=np.nan):
    """A 2-degree curvilinear field whose first rows have 1e30 coordinates (CICE land cells) and fill as data."""
    lon2d, lat2d = np.meshgrid(np.arange(1.0, 360, 2.0), np.arange(-79.0, 90, 2.0))
    data = np.ones(lon2d.shape)
    lon2d[:5], lat2d[:5], data[:5] = 1e30, 1e30, fill
    return xr.DataArray(data, coords={"lon": (("j", "i"), lon2d), "lat": (("j", "i"), lat2d)}, dims=["j", "i"], name=name)


def test_mask_invalid_cells():
    """Cells with invalid coordinates are moved to a finite placeholder and masked; valid grids are untouched."""
    grid = _curvilinear_field("siconc").to_dataset()
    masked = mask_invalid_cells(grid)
    assert int((~masked["mask"]).sum()) == 5 * grid.sizes["i"]
    assert valid_coords(masked)
    assert "mask" not in mask_invalid_cells(grid.isel(j=slice(5, None)))

    # the masked placeholders are not counted as coincident cells, and stay masked
    final = mask_coincident_cells(masked)
    assert bool((final["mask"] == masked["mask"]).all())


def test_supporter_interp_invalid_coords_masked():
    """An ocean field of another shape with invalid coordinates and missing data on some cells (e.g. NorESM2
    CICE siconc) gets new weights with those cells masked; with data on them (undeclared fill values, e.g.
    CMCC-CM2-VHR4 siconc) or without valid cells it raises."""
    lon, lat = np.arange(0.5, 360, 10.0), np.arange(-85, 90, 10.0)
    targetgrid = xr.Dataset({"tas": (("lat", "lon"), np.zeros((len(lat), len(lon))))}, coords={"lon": lon, "lat": lat})
    atmdict = {"maskfile": "", "gridfile": "", "areafile": ""}
    ocedict = {"maskfile": "", "gridfile": "", "areafile": "tests/data/omip/domain_cfg.nc"}
    support = Supporter({"atm": "oifs", "oce": "nemo"}, atmdict, ocedict, areas=False, remap=True, targetgrid=targetgrid)

    sic = _curvilinear_field("siconc")
    interpolator = support.get_interp(sic, "oce")
    assert interpolator is not support.oceinterpolator and interpolator.fix is None
    final = interpolator.interpolate(sic).values
    assert np.isfinite(final).any()
    assert np.allclose(final[np.isfinite(final)], 1.0)

    # data on the invalid cells, or no valid cell at all: error
    with pytest.raises(ValueError, match="invalid lon/lat"):
        support.get_interp(_curvilinear_field("siconc", fill=1e30), "oce")
    with pytest.raises(ValueError, match="invalid lon/lat"):
        support.get_interp(sic.isel(j=slice(0, 5)), "oce")


@pytest.mark.parametrize(
    "lon, lat, expected",
    [
        ([0.0, 359.0], [-90.0, 90.0], True),
        ([-180.0, 720.0], [0.0, 0.0], True),
        ([np.nan, 0.0], [0.0, 0.0], False),
        ([0.0, 0.0], [0.0, 90.5], False),
        ([-1e30, 0.0], [0.0, 0.0], False),
    ],
)
def test_valid_coords(lon, lat, expected):
    xfield = xr.DataArray(np.zeros(2), coords={"lon": ("cell", lon), "lat": ("cell", lat)}, dims=["cell"])
    assert valid_coords(xfield) is expected
