"""
Shared functions for Support class for ecmean
"""

import logging
import os
from glob import glob

import numpy as np
import xarray as xr
import xesmf as xe

from ecmean.libs.areas import AreaCalculator
from ecmean.libs.files import inifiles_priority
from ecmean.libs.ncfixers import xr_preproc

loggy = logging.getLogger(__name__)

# cells sharing their coordinates with more than this number of cells are placeholders (see mask_coincident_cells)
MAX_COINCIDENT_CELLS = 10

# mask to be searched
atm_mask_names = ["lsm", "sftlf"]
oce_mask_names = ["lsm", "sftof", "mask_opensea"]


class Supporter:
    """
    Support class for ecmean, including areas and masks to be used
    in global mean and performance indices
    """

    def __init__(self, component, atmdict, ocedict, areas=True, remap=False, targetgrid=None):
        """Class for masks, areas and interpolation (xESMF-based)
        for both atmospheric and oceanic component"""

        loggy.debug("Running with xesmf version %s", xe.__version__)

        # define the basics
        self.atmareafile = inifiles_priority(atmdict)
        self.oceareafile = inifiles_priority(ocedict)
        self.atmmaskfile = atmdict["maskfile"]
        self.ocemaskfile = ocedict["maskfile"]
        self.atmcomponent = component["atm"]
        self.ocecomponent = component["oce"]
        self.targetgrid = targetgrid

        # remapping default
        self.ocefix, self.oceremap = None, None
        self.atmfix, self.atmremap = None, None

        # areas and masks, left undefined when the component is missing (amip/omip cases)
        self.atmmask = None
        self.atmarea = None
        self.ocemask = None
        self.ocearea = None

        if self.atmareafile:
            # loading and examining atmospheric file
            self.atmfield = self.load_area_field(self.atmareafile, comp="atm")
            self.atmgridtype = identify_grid(self.atmfield)
            loggy.info("Atmosphere grid is is a %s grid!", self.atmgridtype)

            # compute atmopheric area
            if areas:
                self.atmarea = self.make_areas(self.atmgridtype, self.atmfield)

            # initialize the interpolation for atmosphere
            if self.targetgrid and remap:
                self.atmfix, self.atmremap = self.make_atm_interp_weights(self.atmfield)

            # init the land-sea mask for atm: if missing, the variables that need it
            # are dropped later by Diagnostic.configure_amip_omip_cpld()
            if self.atmmaskfile:
                self.atmmask = self.make_atm_masks()
            else:
                loggy.warning("No atmospheric land-sea mask available: land/ocean masked variables will be skipped.")

        # do the same if oceanic file is found
        if self.oceareafile:
            self.ocefield = self.load_area_field(self.oceareafile, comp="oce")
            self.ocegridtype = identify_grid(self.ocefield)
            loggy.info("Oceanic grid is is a %s grid!", self.ocegridtype)

            # compute oceanic area
            if areas:
                self.ocearea = self.make_areas(self.ocegridtype, self.ocefield)

            # init the ocean interpolation
            if self.targetgrid and remap:
                self.ocefix, self.oceremap = self.make_oce_interp_weights(self.ocefield)

            # ocean mask
            if self.ocemaskfile:
                self.ocemask = self.make_oce_masks()
            else:
                # if it is missing, when remapping I can use the atmospheric one, if available
                if self.targetgrid and remap and self.atmmask is not None:
                    self.ocemask = self.atmmask
                # otherwise, no solution!
                else:
                    loggy.warning("No mask available for oceanic vars, this might lead to inconsistent results...")

    def make_atm_masks(self):
        """Create land-sea masks for atmosphere model"""

        # prepare ATM LSM
        if self.atmmaskfile:
            loggy.info("maskatmfile is %s", self.atmmaskfile)
        self.atmmaskfile = check_file_exist(self.atmmaskfile)

        if self.atmcomponent == "oifs":
            # create mask: opening a grib and loading only lsm to avoid
            # inconsistencies in the grib structure ->
            # see here https://github.com/ecmwf/cfgrib/issues/13
            mask = xr.open_mfdataset(
                self.atmmaskfile, engine="cfgrib", indexpath=None, filter_by_keys={"shortName": "lsm"}, preprocess=xr_preproc
            )["lsm"]

        elif self.atmcomponent in ["cmoratm", "globo"]:
            dmask = xr.open_mfdataset(self.atmmaskfile, preprocess=xr_preproc)
            mvar = [var for var in dmask.data_vars if var in atm_mask_names]
            # the case we cannot find the variable we are looking for in the required file
            if len(mvar) > 0:
                mask = fix_mask_values(dmask[mvar[0]])
            else:
                raise KeyError(f"ERROR: make_atm_masks -> Cannot find mask variable in {self.atmmaskfile}")

        else:
            raise KeyError("ERROR: make_atm_masks -> Atmospheric component not supported!")

        # loading the mask to avoid issues with xesmf
        mask = mask.load()

        # interp the mask if required
        if self.atmremap is not None:
            if self.atmfix:
                mask = self.atmfix(mask, keep_attrs=True)
            mask = self.atmremap(mask, keep_attrs=True)

        return mask

    def make_oce_masks(self):
        """Create land-sea masks for oceanic model. This is used only for CMIP"""

        # prepare ocean LSM:
        if self.ocemaskfile:
            loggy.info("maskocefile is %s", self.ocemaskfile)
        self.ocemaskfile = check_file_exist(self.ocemaskfile)

        if self.ocecomponent in ["cmoroce", "nemo"]:
            dmask = xr.open_mfdataset(self.ocemaskfile, preprocess=xr_preproc)

            mvar = [var for var in dmask.data_vars if var in oce_mask_names]
            # the case we cannot find the variable we are looking for in the required file
            if len(mvar) > 0:
                mask = fix_mask_values(dmask[mvar[0]])
            else:
                loggy.warning(
                    "No mask array found in %s for oceanic vars, this might lead to inconsistent results...", self.ocemaskfile
                )
                return None

        else:
            raise KeyError("ERROR: make_oce_masks -> Oceanic component not supported!")

        # load mask to avoid issue with xesmf
        mask = mask.load()

        # interp the mask if required
        if self.oceremap is not None:
            # if self.ocefix is not None:
            #    mask = self.ocefix(mask, keep_attrs=True)
            mask = self.oceremap(mask, keep_attrs=True)

        return mask

    def load_area_field(self, areafile, comp):
        """Loading files for area and interpolation.
        A data file can be used as gridfile: only its first time step is loaded, since the grid is all we need."""

        if areafile:
            loggy.info("%smareafile is %s", comp, areafile)
        areafile = check_file_exist(areafile)
        xfield = xr.open_mfdataset(areafile, preprocess=xr_preproc)
        if "time" in xfield.dims:
            xfield = xfield.isel(time=0)
        return xfield.load()

    def make_areas(self, gridtype, xfield):
        """Create weights for area operations.
        Minimal structure."""

        # this might be universal, but keep this as for supported components only
        if "areacello" in xfield.data_vars:  # as oceanic CMOR case
            return xfield["areacello"]
        elif "cell_area" in xfield.data_vars:  # as ECE4 NEMO case for nemo-initial-state.nc
            return xfield["cell_area"]
        elif "e1t" in xfield.data_vars:  # ECE4 NEMO case for domaing_cfg.nc
            return xfield["e1t"] * xfield["e2t"]
        else:  # automatic solution, wish you luck!
            return AreaCalculator().calculate_area(xfield, gridtype)

    def get_interp(self, xfield, domain):
        """Return the interpolators (fix, remap) for the horizontal grid of a field.

        The default interpolators are built from the inifiles (areafile/gridfile/maskfile) and are used
        whenever the field lies on that grid. Some variables do not: staggered winds and stresses
        (e.g. UKESM ua/va on 145 latitudes, tauu on longitudes shifted by half a cell) or a sea-ice grid
        without the halo of the ocean one (e.g. CICE siconc on NorESM2). For those, new weights are computed
        from the field coordinates: slower, but always consistent with the data.
        Fields needing a fixer (OIFS reduced gaussian grid) always use the default interpolators.
        Weights are never computed from invalid coordinates (fill values, see valid_coords): a field with the
        same horizontal shape as the inifiles grid falls back to the default interpolators (e.g. HadGEM3-GC31-HH
        siconc, whose longitudes are mostly -1e30 on the ORCA12 grid of tos). An ocean field of another shape on a
        curvilinear grid whose data are missing on all the invalid cells gets new weights with those cells masked
        (see mask_invalid_cells, e.g. CICE siconc on NorESM2, with 1e30 coordinates on land); any other field raises.

        Args:
            xfield (xarray.DataArray): Field to be interpolated, with lon and lat coordinates.
            domain (str): Domain of the field, "atm" or "oce".

        Returns:
            tuple: The fix (None if not needed) and remap objects.

        Raises:
            ValueError: If the field coordinates are invalid, its shape differs from the inifiles grid and its
                invalid cells cannot be masked (atmospheric or regular grid, no valid cell, data on invalid cells).
        """
        fix = getattr(self, f"{domain}fix")
        remap = getattr(self, f"{domain}remap")
        inifield = getattr(self, f"{domain}field")
        if remap is None or fix is not None or same_grid(xfield, inifield):
            return fix, remap

        if not valid_coords(xfield):
            if all(xfield[coord].shape == inifield[coord].shape for coord in ["lon", "lat"]):
                loggy.warning(
                    "%s has invalid lon/lat coordinates: using the %s inifiles interpolation weights", xfield.name, domain
                )
                return fix, remap
            # the invalid cells can be masked only if the file marks them as missing in the data too: data on
            # them means undeclared fill values (e.g. 1e30 on land in CMCC-CM2-VHR4 siconc, also on cells with
            # valid coordinates), which would give garbage PIs. Checking it computes the time means once more.
            lon, lat = xfield["lon"], xfield["lat"]
            valid = valid_lon(lon) & valid_lat(lat)
            if domain != "oce" or lon.dims != lat.dims or not bool(valid.any()) or bool(xfield.where(~valid).notnull().any()):
                raise ValueError(f"{xfield.name} has invalid lon/lat coordinates and is not on the {domain} inifiles grid")

        loggy.warning("%s is not on the %s inifiles grid: computing new interpolation weights", xfield.name, domain)
        grid = xfield.to_dataset(name="grid")
        return getattr(self, f"make_{domain}_interp_weights")(grid)

    def make_atm_interp_weights(self, xfield):
        """Create atmospheric interpolator weights.

        Args:
            xfield (xarray.Dataset): The field providing the source grid.

        Returns:
            tuple: The fix and remap objects.
        """

        if self.atmcomponent == "oifs":
            # this is to get lon and lat from the Equator
            xname = list(xfield.data_vars)[-1]
            m = xfield[xname].load()
            # use numpy since it is faster
            g = np.unique(m.lat.data)
            f = np.unique(m.sel(cell=m.lat == g[int(len(g) / 2)]).lon.data)

            # this creates a a gaussian non reduced grid
            gaussian_regular = xr.Dataset({"lon": (["lon"], f), "lat": (["lat"], g)})

            # use nearest neighbour to remap to gaussian regular
            fix = xe.Regridder(xfield[xname], gaussian_regular, method="nearest_s2d", locstream_in=True, periodic=True)

            # create bilinear interpolator
            remap = xe.Regridder(fix(xfield[xname]), self.targetgrid, periodic=True, method="bilinear")

        elif self.atmcomponent in ["cmoratm", "globo"]:
            fix = None
            # nearest neighbour for unstructured grids (e.g. CESM spectral element), as for the ocean
            if identify_grid(xfield) == "unstructured":
                remap = xe.Regridder(xfield, self.targetgrid, method="nearest_s2d", locstream_in=True, periodic=True)
            else:
                remap = xe.Regridder(xfield, self.targetgrid, periodic=True, method="bilinear")

        else:
            raise KeyError("ERROR: Atm weights not defined for this component, this cannot be handled!")

        return fix, remap

    def make_oce_interp_weights(self, xfield):
        """Create oceanic interpolator weights.

        Args:
            xfield (xarray.Dataset): The field providing the source grid.

        Returns:
            tuple: The fix and remap objects.

        """

        if self.ocecomponent in ["nemo", "cmoroce"]:
            if "areacello" in xfield.data_vars:  # CMOR case
                xname = "areacello"
            elif "cell_area" in xfield.data_vars:  # ECE4 NEMO case for nemo-initial-state.nc
                xname = "cell_area"
            else:
                # tentative extraction
                xname = list(xfield.data_vars)[-1]
        else:
            raise KeyError("ERROR: Oce weights not defined for this component, this cannot be handled!")

        gridtype = identify_grid(xfield)

        # placeholder and invalid cells are masked, target cells without valid source are NaN instead of zero
        grid = mask_coincident_cells(mask_invalid_cells(xfield[[xname]]))

        # Use the nearest neighbor method for unstructured grids and for grids with placeholder cells,
        # for which ESMF bilinear weights still take hours (tested on the 0.1 degree POP grid of CESM)
        if gridtype in ["unstructured"] or "mask" in grid:
            remap = xe.Regridder(
                grid,
                self.targetgrid,
                method="nearest_s2d",
                locstream_in=gridtype in ["unstructured"],
                periodic=True,
                unmapped_to_nan=True,
            )
        else:
            # Use the bilinear method for regular or curvilinear grids
            remap = xe.Regridder(
                grid,
                self.targetgrid,
                method="bilinear",
                periodic=True,
                ignore_degenerate=True,
                unmapped_to_nan=True,
            )

        return None, remap


def same_grid(xfield, grid):
    """Check whether a field lies on a given horizontal grid, comparing lon and lat coordinates.

    Args:
        xfield (xarray.DataArray or xarray.Dataset): Field with lon and lat coordinates.
        grid (xarray.DataArray or xarray.Dataset): Reference grid with lon and lat coordinates.

    Returns:
        bool: True if lon and lat have the same shape and (nearly) the same values.
    """
    return all(
        xfield[coord].shape == grid[coord].shape and np.allclose(xfield[coord], grid[coord], equal_nan=True)
        for coord in ["lon", "lat"]
    )


def valid_coords(xfield):
    """Check whether the lon and lat coordinates of a field are physically valid.

    Some published files carry fill values in their coordinates (e.g. -1e30 longitudes for HadGEM3-GC31-HH
    siconc, 1e20 for CMCC-CM2-VHR4 siconc): interpolation weights built on them give silent garbage.
    Longitudes are accepted in [-360, 720] to allow for the different conventions and the halo of tripolar grids.

    Args:
        xfield (xarray.DataArray or xarray.Dataset): Field with lon and lat coordinates.

    Returns:
        bool: True if all coordinates are finite, with |lat| <= 90 and lon within [-360, 720].
    """
    return bool(valid_lon(xfield["lon"].values).all() and valid_lat(xfield["lat"].values).all())


def valid_lon(lon):
    """Elementwise check of longitudes: finite and within [-360, 720] (see valid_coords)."""
    return np.isfinite(lon) & (lon >= -360) & (lon <= 720)


def valid_lat(lat):
    """Elementwise check of latitudes: finite and within [-90, 90] (see valid_coords)."""
    return np.isfinite(lat) & (np.abs(lat) <= 90)


def mask_invalid_cells(grid):
    """Mask the cells of a grid whose coordinates are not physically valid, for xESMF.

    Some sea-ice files carry fill values in the coordinates of the cells where the model has no data (e.g. 1e30
    on the land cells of the CICE grid of NorESM2). ESMF needs finite coordinates, so those cells are moved to a
    placeholder location (lon = lat = 0) and masked: they never enter the weights, whatever their data.
    Grids with lon and lat on different dimensions (regular grids) cannot be masked cell by cell and are
    returned unchanged.

    Args:
        grid (xarray.Dataset): Grid with lon and lat coordinates.

    Returns:
        xarray.Dataset: The grid with a mask variable (1 valid, 0 invalid), honoured by xESMF, if needed.
    """
    lon, lat = grid["lon"], grid["lat"]
    if lon.dims != lat.dims:
        return grid
    valid = valid_lon(lon) & valid_lat(lat)
    if bool(valid.all()):
        return grid
    loggy.warning("%d cells have invalid lon/lat coordinates: masked", int((~valid).sum()))
    grid = grid.assign_coords(lon=lon.where(valid, 0.0), lat=lat.where(valid, 0.0))
    return grid.assign(mask=(lon.dims, valid.values))


def mask_coincident_cells(grid):
    """Mask the cells of a grid that share their coordinates with many other cells, for xESMF.

    Some models fill the cells outside the model domain with a constant longitude and latitude (e.g. the POP
    grid of CESM1-CAM5-SE-HR, where a third of the cells sit at lon = lat = -1 with valid-looking data). Millions
    of coincident points make the ESMF weights generation pathologically slow (hours instead of seconds) and
    would be used as data at that location. The folds and halos of tripolar grids duplicate a location a few
    times only (less than MAX_COINCIDENT_CELLS) and are left untouched. Regular grids are returned unchanged.
    Cells already masked (e.g. by mask_invalid_cells) are not counted and stay masked.

    Args:
        grid (xarray.Dataset): Grid with lon and lat coordinates, and optionally a mask variable.

    Returns:
        xarray.Dataset: The grid with a mask variable (1 valid, 0 placeholder), honoured by xESMF, if needed.
    """
    lon, lat = grid["lon"], grid["lat"]
    if lon.dims != lat.dims:
        return grid
    keep = grid["mask"].values.astype(bool) if "mask" in grid else np.ones(lon.shape, dtype=bool)
    _, inverse, counts = np.unique((lon.values + 1j * lat.values)[keep], return_inverse=True, return_counts=True)
    coincident = np.zeros(lon.shape, dtype=bool)
    coincident[keep] = counts[inverse.ravel()] > MAX_COINCIDENT_CELLS
    if coincident.any():
        loggy.warning(
            "%d cells share their coordinates with more than %d other cells: masked as placeholders",
            coincident.sum(),
            MAX_COINCIDENT_CELLS,
        )
        grid = grid.assign(mask=(lon.dims, keep & ~coincident))
    return grid


def check_file_exist(file):
    """Simple check to verify that a file to be loaded is defined and found on disk

    Args:
        file: path or glob pattern of the file, None or empty string if not defined

    Returns:
        the first file matching the path/pattern

    Raises:
        KeyError: if the file is not defined or no existing file matches
    """

    if not file:
        raise KeyError("ERROR: file not defined!")
    matches = glob(file)
    if not matches or not os.path.isfile(matches[0]):
        raise KeyError(f"ERROR: {file} cannot be found")
    return matches[0]


def fix_mask_values(mask):
    """
    Function to normalize the mask whatever format. By convention in ECmean
    masks are 1 over land and 0 over the ocean. It might cause a bit of slowdown since we
    need to load the data
    """

    if "time" in mask.dims:
        mask = mask.isel(time=0).squeeze()

    # safety filler
    mask = mask.fillna(0)

    # if it is a percentage
    if mask.max() > 99:
        loggy.info("%s is being normalized", mask.name)
        mask = mask / 100

    # if it is an ocean mask
    if mask.mean() > 0.5:
        loggy.info("%s is being flipped", mask.name)
        mask = abs(1 - mask)

    return mask


def identify_grid(xfield):
    """Receiveng an xarray object (DataArray or Dataset) investigates its coordinates
    and dimensions and provide the grid type (regular, gaussian, curvilinear,
    gaussian reduced, unstructured). It assumes that data is defined by 'lon' and 'lat'
    dimensions

    Args :
        xfield:

    Returns
        string with the grid type

    """

    # if the coordinates are lon/lat proceed
    if all(x in xfield.coords for x in ["lon", "lat"]):
        # if dimensions are lon/lat as well, this is a regular grid
        if all(x in xfield.dims for x in ["lon", "lat"]):
            lat = xfield.coords["lat"]

            # if lat grid spacing is equal, is regular lonlat, otherwise gaussian
            if np.isclose((lat[3] - lat[2]).values, (lat[1] - lat[0]).values):
                return "lonlat"
            return "gaussian"

        # if the coords are 2D, we are curvilinear
        if xfield.coords["lon"].ndim == 2 and xfield.coords["lat"].ndim == 2:
            return "curvilinear"

        # check the first four elements of the grid (arbitrary)
        lat = xfield.coords["lat"].values[0:5]

        # if they are all the same, we have a gaussian reduced, else unstructured
        if (lat == lat[0]).all():
            return "gaussian_reduced"

        return "unstructured"

    raise ValueError("Cannot find any lon/lat dimension, aborting...")
