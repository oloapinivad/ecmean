Performance Indices
===================

Main concepts
^^^^^^^^^^^^^

The ``performance_indices`` command is based on the ``performance_indices.py`` script which computes the `Reichler and Kim Performance Indices <https://journals.ametsoc.org/view/journals/bams/89/3/bams-89-3-303.xml>`_, usually known as PIs.
Some minor differences from the original definition have been introduced, so that the PIs are computed on a common grid (user defined, 1deg by default) rather than on the original observational grid.

From the original definition a few improvements have been introduced, producing the PIs also for a set of selected regions and seasons.

PIs are computed as the root mean square error of a 2D field normalized by the interannual variance estimated from the observations, as follows:

.. math::

   \text{PI} = \frac{\sum \left( \text{Model climatology} - \text{Observation climatology} \right)^2}{\text{Observation variance}}

Larger values imply worse performance of the climate models.
For sake of simplicity, they can be normalized by the CMIP6 ensemble average,
so that values smaller than one imply better results than CMIP6 ensemble average.

.. note::

   3D fields (e.g. zonal wind, temperature, etc.) are treated as 2D fields by performing the zonal average.
   All vertical levels are considered, and if a mismatch is found between the model and the observations, the model data are linearly interpolated to the observation grid.

Usage
^^^^^

Running the performance indices evaluation is rather simple::

   performance_indices EXP Y1 Y2


Positional Arguments
--------------------

  EXP
    Experiment identification.

  Y1
    Starting year of analysis.

  Y2
    Final year of analysis.


Optional Arguments
------------------

.. option:: -h, --help

   Show this help message and exit.

.. option:: --version

   Show |ecmean|'s version number and exit.

.. option:: -l LOGLEVEL, --loglevel LOGLEVEL

   Define the level of logging. The default is 'warning'.

.. option:: -j NUMPROC

   Specify the number of processors to use.

.. option:: --tool TOOL

   Tool used for the horizontal interpolation on the climatology grid: ``ESMF`` (the default, through xESMF)
   or ``CDO`` (through `smmregrid <https://github.com/jhardenberg/smmregrid>`_, which requires CDO >= 2.6.2).
   Both use bilinear interpolation, with nearest neighbour on unstructured and gaussian reduced grids.

.. option:: -c CONFIG, --config CONFIG

   Set up a specific configuration file. The default is ``config.yml`` in the current directory.

.. option:: -i INTERFACE, --interface INTERFACE

   Set up a specific interface file, overriding the configuration specified in ``config.yml``.

.. option:: -m MODEL, --model MODEL

   Specify the model name.

.. option:: -e ENSEMBLE, --ensemble ENSEMBLE

   Specify the variant label (i.e., ripf number for cmor), overriding the configuration specified in ``config.yml``. Default is r1i1p1f1.

.. option:: --consortium CONSORTIUM

   Specify the consortium name (CMOR institution_id, e.g. EC-Earth-Consortium), overriding the configuration specified in ``config.yml``. Default is any (``*``).

.. option:: --mip MIP

   Specify the MIP name (CMOR activity_id, e.g. CMIP, HighResMIP), overriding the configuration specified in ``config.yml``. Default is CMIP.

.. option:: -o DIR, --outputdir DIR

   Specify the path of the output directory. This will create YAML and PDF folders for tables and figures.

.. option:: --climatology CLIMATOLOGY

   Specify the climatology you want to use. The default is EC26-CMIP. Alternatives are EC26-HIST, EC26-CMIP-HR (for high-resolution simulations) and the deprecated EC24 and EC23.

Examples
^^^^^^^^

Usage example for CMIP6 (running on 12 cores for EC-Earth3 historical)::

   performance_indices historical 1990 1999 -j 12 -m EC-Earth3 -e r1i1p1f1 -i CMIP6

Usage example for EC-Earth4 (running on 4 cores for EC-Earth4 experiment ABC1)::

   performance_indices ABC1 1990 1999 -j 4


Output
^^^^^^

The result is produced in the form of a YAML file, indicating PIs for each variable, region and season, that is stored for later evaluation.
Most importantly, a figure is produced showing a "score card" for the different regions, variables and seasons.

For the sake of simplicity, the PIs figure is shown as the ratio between the model PI and the average value estimated over the (precomputed) ensemble of CMIP6 models.
An example of the output for a single year of the EC-Earth3 historical simulation is shown here below.

.. figure:: _static/pitestfigure.png
   :align: center
   :width: 600px
   :alt: PI for ECearth3

   An example for a single year of the EC-Earth3 historical r1i1p1f1 simulation. Values smaller than one imply better results than CMIP6 ensemble average.

Climatologies available
^^^^^^^^^^^^^^^^^^^^^^^

Currently, EC26 (EC26-CMIP, EC26-HIST and EC26-CMIP-HR) is the supported climatology. The older EC24 and EC23 are still available but deprecated, and they cover different observation periods and are based on different datasets.

.. warning::
   EC24 and EC23 are deprecated and will be removed in a future release.
   Their CMIP6 reference PIs for 3D fields (ta, ua, va, hus) were computed with wrong vertical weights (see issue #150),
   so relative 3D PIs computed with these climatologies are unreliable. Please use EC26-CMIP or EC26-HIST.

EC26
----

This is the updated climatology which further extends EC24 with updated datasets and a more recent reference period when available.

EC26-HIST (1981–2010)
~~~~~~~~~~~~~~~~~~~~~

This configuration is designed for comparison with model simulations using historical forcing or present-day forcing fixed around 1990.

.. include:: tables/climatology_EC26-HIST.rst

The reference PIs are the average over the same 47 CMIP6 models as EC26-CMIP, over 1981-2010, and are built with
``ecmean/utils/cmip6-clim-evaluate.py -c EC26 -t HIST``. The same three rules as for EC26-CMIP (errors in the published data, incomplete period, outliers
above the upper whisker of the boxplot of log10(PI)) decide which PIs enter the average, see the EC26-CMIP section below.
The outlier rule leaves out 18 PIs: ``tas`` of MIROC6, ``pr`` of AWI-ESM-1-1-LR, ``net_sfc`` of ICON-ESM-LR, ``tauu`` of MIROC-ES2L,
``psl`` and ``tos`` of MIROC6 and MIROC-ES2L, ``va`` of ICON-ESM-LR and GISS-E2-1-G, ``ta`` of CNRM-CM6-1 and CNRM-CM6-1-HR,
``sos`` of AWI-CM-1-1-MR, FGOALS-f3-L, ICON-ESM-LR, MIROC6 and MIROC-ES2L, and ``siconc`` of FGOALS-g3.
The reason of each exclusion is stored in the ``excluded`` entry and the models without a valid PI in the ``missing`` entry of the ``cmip6`` block of each variable
in the ``ecmean/climatology/EC26-HIST/pi_climatology_EC26-HIST.yml`` file.

EC26-CMIP (1985–2014)
~~~~~~~~~~~~~~~~~~~~~

This reference dataset is designed for the evaluation of CMIP6 historical simulations against a consistent observational baseline.
It is aligned with the CMIP6 historical period (1985–2014), ensuring temporal consistency between model climatologies and observational targets.

.. include:: tables/climatology_EC26-CMIP.rst

The reference PIs are the average over the CMIP6 models, taken among the 47 models with at least 5 PIs over 1985-2014 and a land-sea mask,
and are built with ``ecmean/utils/cmip6-clim-evaluate.py -c EC26 -t CMIP``.
Three rules, applied in this order, decide whether the PI of a model enters the average of a variable:

1. **Errors in the published data**, listed by hand in the script: wind stress with flipped sign
   (``tauu``/``tauv`` of CMCC-CM2-HR4, CMCC-CM2-SR5, CMCC-ESM2 and FGOALS-f3-L), undeclared fill values (``ta``/``ua``/``va`` of E3SM-1-1,
   ``ta`` of E3SM-1-1-ECA, ``hus`` of GISS-E2-1-G) and snowfall published over land only, which leaves the ocean-masked ``net_sfc``
   with coastal cells (CESM2, CESM2-FV2, CESM2-WACCM-FV2).
2. **Incomplete period**: less than 80% of the years (24 of 30) found in the archive
   (``hus``/``tauu``/``tauv``/``va`` of EC-Earth3-Veg, with 11-16 years).
3. **Outliers**: a global annual PI above the upper whisker of the boxplot of the models left, i.e. the third quartile plus 1.5 times
   the interquartile range. The boxplot is drawn on the base-10 logarithm of the PIs, which are positive and close to log-normal,
   as for the variance filter of the climatology. Only the upper whisker is used, since a very low PI is a good model and not an error.
   A model beyond the whisker is left out for all the seasons and regions of that variable.

.. note::
   The outlier rule leaves out 18 PIs: ``tas`` of MIROC6, ``net_sfc`` of ICON-ESM-LR, ``tauu`` of MIROC-ES2L, ``psl`` and ``tos`` of MIROC6 and MIROC-ES2L,
   ``va`` of ICON-ESM-LR and GISS-E2-1-G, ``ta`` of CNRM-CM6-1, CNRM-CM6-1-HR and CNRM-ESM2-1,
   ``sos`` of AWI-CM-1-1-MR, FGOALS-f3-L, ICON-ESM-LR, MIROC6 and MIROC-ES2L, and ``siconc`` of FGOALS-g3.
   The reason of each exclusion (with the PI and the whisker for the outliers) is stored in the ``excluded`` entry of the ``cmip6`` block of each variable,
   next to the ``models`` used. The ``missing`` entry lists the models without a valid PI for that variable, i.e. with no data available.

Properties of the climatology - such as which interpolation method and which CMIP6 models have been used - can be inspected by looking at the ``ecmean/climatology/EC26-CMIP/pi_climatology_EC26-CMIP.yml`` file.

EC26-CMIP-HR (1985–2014)
~~~~~~~~~~~~~~~~~~~~~~~~

This climatology is designed for the evaluation of high-resolution simulations, such as those of HighResMIP.
It uses exactly the same observational datasets, grid and period as EC26-CMIP: the files of the observational climatology are not duplicated
and are shared with EC26-CMIP (the ``r360x180`` folder of EC26-CMIP-HR is a link to the one of EC26-CMIP).
What differs are the reference PIs, which are computed on the HighResMIP ``hist-1950`` simulations instead of the CMIP6 ``historical`` ones,
so that the relative PIs of a high-resolution model are normalised by the skill of the other high-resolution models.
The reference PIs are the average over the models providing each variable, built with ``ecmean/utils/cmip6-clim-evaluate.py -c EC26 -t CMIP --highresmip``.
The number of models is therefore smaller than for EC26-CMIP and differs from variable to variable (see the table below).

.. include:: tables/climatology_EC26-CMIP-HR.rst

The same three rules of EC26-CMIP decide which PIs enter the average:

* errors in the published data: ``sos`` of CESM1-CAM5-SE-HR (negative salinity, down to -181, over about 7000 ocean cells, mostly in the Baltic Sea and on the Siberian shelf) and
  ``siconc`` of CMCC-CM2-VHR4 (undeclared fill values in its coordinates and data);
* incomplete period: ``tas`` of BCC-CSM2-HR (14 of 30 years). The ``tos`` of AWI-CM-1-1-HR, whose simulation ends in 2010, is kept with 26 years;
* outliers: ``tas`` of CNRM-CM6-1-HR (PI 61, against 14-22 of the other models), ``ta`` of CNRM-CM6-1-HR (197) and INM-CM5-H (51), against 8-19,
  and ``va`` of CNRM-CM6-1-HR (18) and INM-CM5-H (21), against 2-11.

.. note::
   Not all the models provide all the variables. MPI-ESM1-2-XR has no land-sea mask and does not provide the PIs that need it (``tas``, ``net_sfc``, ``tauu``, ``tauv``).
   CESM1-CAM5-SE-HR has no land-sea mask either and, among the atmospheric fields, publishes only ``psl``: it provides ``psl``, ``tos`` and ``siconc``.
   AWI-CM-1-1-HR publishes ocean data only (no atmosphere and no ``siconc``): it provides ``tos`` and ``sos``.

   With 6 to 10 models per variable the quartiles, and so the whiskers, depend on how the models happen to cluster: the outlier rule is less
   robust than for EC26-CMIP, as are the reference PIs. Large PIs inside the whiskers are kept, e.g. the ``hus`` of CNRM-CM6-1-HR (79) and INM-CM5-H (72)
   and the ``sos`` of AWI-CM-1-1-HR (71, dominated by the Baltic Sea) and BCC-CSM2-HR (50, Red Sea).

   The models used for each variable, the reasons of each exclusion and the models without data are stored in the ``models``, ``excluded`` and ``missing``
   entries of the ``cmip6`` block of each variable in the ``ecmean/climatology/EC26-CMIP-HR/pi_climatology_EC26-CMIP-HR.yml`` file.

EC24 (deprecated)
-----------------

This is an upgrade of EC23 with the following improvements:
  - It is scaled to 1985-2014, to be consistent with the CMIP6 historical simulations.
  - It removes data above 10hPa for 3D fields, to avoid unrealistic large PIs due to stratospheric low variances.
  - It extend the amount of regions to be considered, allowing also for Northern/Southern Hemisphere, Equatorial and South/North Pole regions.
  - It includes more climate models, that now ranges between 10 to 15 according to the variable.

Properties of the climatology - such as which interpolation method and which CMIP6 models have been used - can be inspected by looking at the ``ecmean/climatology/EC24/pi_climatology_EC24.yml`` file.

.. include:: tables/climatology_EC24.rst

EC23 (deprecated)
-----------------
This is built with high-resolution data (e.g. CRU, ERA5, MSWEP, etc.) and defined on a 1x1 deg resolution for year 1990-2019. It uses a 30-year time window for CMIP6 models.

Properties of the climatology - such as which interpolation method and which CMIP6 models have been used - can be inspected by looking at the ``ecmean/climatology/EC23/pi_climatology_EC23.yml`` file.


.. list-table:: Data used in EC23 climatology
   :header-rows: 1
   :widths: 30 30 30

   * - **Variable**
     - **Observations**
     - **Models**
   * - 2m temperature (land-only)
     - CRU TS 4.05, 1990-2019
     - 11 CMIP6 models over 1981-2010
   * - Precipitation
     - MSWEP, 1990-2019
     - 12 CMIP6 models over 1981-2010
   * - Net surface radiation
     - NOCS, 1990-2014
     - 8 CMIP6 models over 1981-2010
   * - Eastward wind stress
     - ORAS5, 1990-2019
     - 10 CMIP6 models over 1981-2010
   * - Meridional wind stress
     - ORAS5, 1990-2019
     - 10 CMIP6 models over 1981-2010
   * - Mean sea level pressure
     - ERA5, 1990-2019
     - 11 CMIP6 models over 1981-2010
   * - Zonal wind
     - ERA5, 1990-2019
     - 11 CMIP6 models over 1981-2010
   * - Meridional wind
     - ERA5, 1990-2019
     - 11 CMIP6 models over 1981-2010
   * - Air temperature
     - ERA5, 1990-2019
     - 11 CMIP6 models over 1981-2010
   * - Specific humidity
     - ERA5, 1990-2019
     - 10 CMIP6 models over 1981-2010
   * - Sea surface temperature
     - ESA-CCI-L4
     - 12 CMIP6 models over 1981-2010
   * - Sea surface salinity
     - ORAS5, 1990-2019
     - 8 CMIP6 models over 1981-2010
   * - Sea ice concentration
     - ESA-CCI-L4
     - 6 CMIP6 models over 1981-2010



Climatology computation
^^^^^^^^^^^^^^^^^^^^^^^

Climatology is computed by the ``ecmean/utils/clim-create.py`` script, which is included in the repository for documentation.
It is based on a YML file which is tells the script where to retrieve the data, identifying all the required data folder, names and description.
The tool loops over the variable and produces the yearly and seasonal average of the climate, as well as the interannual variance required for PIs.
In the remote case you would like to develop a new climatology, you can create your own YML file and run the script to produce the reference climatology.
An example YML as `create-clim-wilma-EC26.yml` is provided in the repository.

Variance normalization
^^^^^^^^^^^^^^^^^^^^^^^

PIs strongly depend on the interannual variance of the reference datasets. Some datasets have extremely low values which lead to unrealistically large PIs.
To avoid that grid points with unrealistic low variance affect the computation of the PIs, a filter to exclude outlier is introduced.

For EC26 climatology, the filter is based on a combination of two constraints. The minimum accepted variance is defined by the maximum value between
- The 3-sigma from the mean the log10 distribution
- The 0.1% of the median variance of the log10 distribution.
If a grid point is below the minimum accepted variance, a clipping strategy is applied and the variance is set to the minimum accepted variance.

For EC24 and EC23 climatology, the filter is based on a single constraint, which is the 5-sigma from the mean of the log10 distribution.
This is based on the 5-sigma of the log10 distribution of each variable and each season.
If the variance of a grid point is above or below the 5-sigma, the grid point is excluded from the computation of the PIs.


CMIP6 comparison
^^^^^^^^^^^^^^^^

Once the climatology is created, the script ``ecmean/utils/cmip6-clim-evaluate.py`` is used to run iteratively on a set
of CMIP6 models and to compute the multi model mean of the PIs (for each region and season).
A single ensemble member is used for each CMIP6 model, which is regridded toward the climatology grid.
For CMIP6 models, a 30-year time window is used.
This is then stored in the ``ecmean/climatology/{clim}/pi_climatology_{clim}.yml`` and then used to provide a ratio between the original PI and the CMIP6 ensemble.

Following the same script, it would be possible to create a new comparison set to be used to scale the results of the PI, but at this stage
this is not yet possible.
