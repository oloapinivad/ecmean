# Changelog

All notable changes to ecmean will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)

## [Unreleased]

Unreleased is the current development version, which is currently lying in `main` branch.

*IMPORTANT*:
1. GM reference values for `rsns` and `rlns` change in EC26-CMIP/HIST/PDAY: global means move from the Wild (2020) scalars (160 / -56 W/m2) to CERES-EBAF 4.2.1 (about +3.6 / +3.8 W/m2), see the Changed section (#172)
2. The offline reference/climatology tools (`utils/reference-create.py`, `utils/clim-create.py`) now use complete years only: datasets starting or ending mid-year (e.g. CERES-EBAF, from March 2000) no longer average a partial year as if it were complete. The CERES-derived EC26 global-mean references change (regional annual means and std of shortwave fluxes, `year1` becomes 2001) (#175)
3. Performance indices of fields on a grid other than the inifiles one get their own interpolation weights: PIs that were NaN become finite (e.g. UKESM1-0-LL `tauv`, `ua`, `va`; NorESM2 `siconc`), and fields on a shifted grid of the same shape change value (e.g. UKESM1-0-LL `tauu` on u-points, global PI 5.38 -> 4.73) (#182)
4. PI climatologies EC26-CMIP (47 models instead of 15), EC26-HIST (47 instead of 12) and EC26-CMIP-HR (11 instead of 10) are regenerated: the relative PIs of every run change, see the Changed section (#184)

Fixed
- `Supporter.get_interp()` no longer drops ocean fields whose coordinates are fill values only where their data are missing too: those cells are masked (`support.mask_invalid_cells`) before the interpolation weights are built, instead of failing the whole field. This restores NorESM2-LM and NorESM2-MM `siconc` (CICE grid with 1e30 coordinates on land), NaN since #185, to the values of #182 (global PI 8.717 and 4.532 over 1985-2014). Fields with data on the invalid cells (undeclared fill values, e.g. CMCC-CM2-VHR4 `siconc`) still get a NaN PI with an error (#187)
- `utils/config_benchmark.yml` points to the esgpull archive (`CMIP6_esgpull` interface, `/archive/paolo/esgpull`) instead of the `/archive/paolo/cmip6` tree that no longer exists, as `utils/config_create_clim.yml` already does (#184)
- `xesmf>=0.8` is now required in `environment.yml`, `environment-dev.yml`, `pyproject.toml`, the `pypi-test` workflow and the installation docs. Without a bound, the conda solver on Python 3.14/3.15 picked the new Python builds linked to zstd 1.6, for which no `llvmlite` (hence `numba`, `sparse`) exists yet, and fell back to xesmf 0.6.0, which fails with `ModuleNotFoundError: No module named 'ESMF'` on current `esmpy` (#186)
- `Supporter.get_interp()` never computes interpolation weights from invalid field coordinates (non-finite, |lat| > 90 or lon outside [-360, 720]): a field with the shape of the inifiles grid falls back to the inifiles weights with a warning, any other gets a NaN PI with an error. This fixes the silent garbage PIs of HadGEM3-GC31-HH `siconc` (206264, longitudes mostly -1e30) and CMCC-CM2-VHR4 `siconc` (3.4e57) introduced by #182 (#185)
- `open_input_files()` no longer fails on files whose bounds (`time_bnds`, ...) or coordinates differ by rounding: the new fixers `ncfixers.drop_bounds` and `ncfixers.align_coords` are applied only when their symptom shows up (a `MergeError` on a bounds variable; grid points duplicated by the outer join). This restores `net_sfc` for CESM2, CESM2-FV2 and CESM2-WACCM-FV2 (`prsn` differs by rounding); files that opened cleanly are unchanged (#181)
- `LICENSE`: the copyright placeholder is filled in with Paolo Davini (CNR-ISAC) and Jost von Hardenberg (Politecnico di Torino), 2025
- Formulas of the interface files accept again variable names starting with a digit (e.g. `derived: '2t'` for `tas`), broken since the formula parser rewrite (#179)
- Performance indices no longer fail with "Cannot interpolate ... with the current weights" for fields on a grid different from the areafile/gridfile/maskfile one (staggered winds and stresses of HadGEM3/UKESM/ACCESS, CICE sea ice of NorESM2/CMCC): `Supporter.get_interp()` compares lon/lat coordinates with the inifiles grid and computes new weights from the field coordinates when they differ (#182)
- `utils/reference-create.py` gets a `--variables` option to recompute only some variables, keeping the others in the existing reference file (#175)
- `utils/reference-create.py` no longer fails on variables whose name is not a valid formula token (e.g. `2t` for `tas`): a name already present in the input file is used directly (#172)
- The CI coverage job installs the `tests` extra (`statsmodels`), so `tests/test_utils_reference.py` is no longer skipped there (#175)
- Importing ecmean no longer switches matplotlib to the `Agg` backend (figures were not shown in notebooks); only the `global_mean` and `performance_indices` CLIs set it (#174)
- GM references EC26-CMIP/HIST/PDAY: `clt` dataset label is now `CERES EBAF` (was `EBAF_v4.2.1`), as for the other CERES variables; values unchanged (#176)

Changed
- GM references EC26-CMIP/HIST/PDAY: `rsns` and `rlns` now come from CERES-EBAF 4.2.1 (`sfc_net_sw_all_mon`, `sfc_net_lw_all_mon`) instead of Wild (2020), adding regional/seasonal values, `std` and the reference period. `hfss`, `hfls`, `net_sfc`, `net_sfc_nosn` stay on Wild (2020); `gm_reference_EC23.yml` is unchanged (#172)
- `utils/cmip6-clim-evaluate.py`: the CMIP6 model list for the PI climatologies grows from 15 to 47 models, i.e. all models of the esgpull archive with at least 5 PIs over 1985-2014 and a land-sea mask. The HighResMIP list follows the same criteria restricted to high-resolution models: HadGEM3-GC31-HM is added, MPI-ESM1-2-XR (no land-sea mask) is kept only for the PIs that do not need one, CESM1-CAM5-SE-HR (no land-sea mask, `psl` as the only atmospheric field) for `psl`, `tos` and `siconc`, AWI-CM-1-1-HR (ocean data only, no `siconc`) for `tos` and `sos`, and EC-Earth3P-HR moves to `r2i1p2f1`, which also provides `hus`. Three rules, the same for both families, decide which PIs enter the average: (1) errors in the published data, listed by hand in `CMIP6_EXCLUDE` and `HIGHRESMIP_EXCLUDE` (flipped wind-stress sign in CMCC and FGOALS-f3-L, undeclared fill values in E3SM-1-1, GISS-E2-1-G `hus` and CMCC-CM2-VHR4 `siconc`, `net_sfc` of the three CESM2 models whose `prsn` is published over land only, negative `sos` over about 7000 cells in CESM1-CAM5-SE-HR); (2) incomplete period, i.e. less than 24 of the 30 years found in the archive (EC-Earth3-Veg `hus`/`tauu`/`tauv`/`va`, BCC-CSM2-HR `tas`); (3) outliers, i.e. a global annual PI above the upper whisker of the boxplot of log10(PI), which replaces the bias exclusions chosen by hand (18 PIs in EC26-CMIP, e.g. FGOALS-g3 `siconc`, while FGOALS-f3-L `siconc` enters; `tas`/`ta`/`va` of CNRM-CM6-1-HR and `ta`/`va` of INM-CM5-H in EC26-CMIP-HR, where the `hus` of these two models and the `sos` of AWI-CM-1-1-HR and BCC-CSM2-HR are back in). The climatology files list the models without a valid PI in a new `missing` entry next to `excluded`, and the script warns about PI files older than the PI code. HadGEM3-GC31-HH is recomputed with #182 and #185, so its `tauv`, `ua` and `va` (NaN before #182, staggered grid) now enter EC26-CMIP-HR and its `tauu` moves from 4.72 to 4.52. EC26-HIST is regenerated in the same way (47 models over 1981-2010, 18 outlier PIs). The docs tables and notes are updated (#184)

## [v0.3.0]

*IMPORTANT*:
1. 3D performance indices (ta, ua, va, hus) change values (#150)
2. New default climatologies: EC26-CMIP for PI and GM (EC23/EC24 deprecated). Results are not comparable with previous versions (#150)
3. Time means are now accumulated in float64 in a single pass: results may move at the last printed decimal (#168)
4. Breaking: the unused `silent` argument and `-s/--silent` flag are removed; Python 3.9 is no longer supported (minimum 3.10)

Added
- HighResMIP support: `CMIP6_highresmip` interface, nearest-neighbour remapping of unstructured atmospheric grids and of ocean grids with placeholder cells, and `EC26-CMIP-HR` PI climatology with per-model exclusions (#139)
- `consortium` and `mip` options in interface files, CLI and config (#139)
- Atmospheric land-sea mask is now optional (#132)
- LaTeX notation for units in the global mean heatmap (#129)
- Benchmark script `utils/benchmarking.py` with memory sampling and run comparison (#169)
- Python 3.15 support (#164); `AGENTS.md` for contributors and coding agents (#163)

Changed
- Seasonal means computed in a single pass with bounded memory: up to ~5x less memory per worker (#168)
- Performance: files opened and globbed once per variable, workers balanced by load (#155)
- Workers split per variable and shared GM/PI helpers; derived-variable formulas parsed with `ast` (#151, #157)
- `resolution` and config file are read more robustly, with clear errors (#156)
- Documentation: API docs, derived variables, Python usage
- Development: ruff pinned to 0.17.1, Dependabot for GitHub Actions, `pip`/`certifi` minimum versions

Fixed
- Vertical weights for 3D PIs with descending pressure levels (#150)
- A failing variable no longer drops the other variables of its worker (#151)
- `--addnan` forwarded to GM plots; `--line` works with missing variables (#152, #153)
- `heatmap_plot()` loads `data`/`base` from YAML paths (#154)
- Grid detection, empty/missing file patterns and AMIP/OMIP without ocean mask (#156)
- `xr_preproc` no longer fails on conflicting coordinate names and renames `air_pressure` `lev` axes to `plev` (#139)

## [v0.2.2]
- Remove a wrong dependency with esmpy

## [v0.2.1]
- Improve the netcdf fixers to make it easier process multiple data (#146)

## [v0.2.0]

*IMPORTANT*: New project name is now `ecmean` 

- Ruff is now enable as formatter/checker for the entire project (#145)
- Expand tests for new climatologies (#145)
- New climatologies EC26 for both global mean and performance indices (#135, #143, #144)
- Various speed up improvement for ECplotter and multiprocessing (#137)
- Support for python==3.14 (#136)
- Refactored colorbar label in performance indices plots; removed kwargs direct title propagation (#133)

## [v0.1.16]

- Allow title override in global mean and performance indices plots (#130)
- Support for EC-Earth4 regular grid from OIFS

## [v0.1.15]

- Fixed a bug in the heatmap production for global mean

## [v0.1.14]

- Cleaner command line arguments, notably loglevel -l instead -v (#120)
- Refactor of plotting routines in to the `ECPlotter()` class (#120)
- Output file in lower cases, e.g `pdf` instead of `PDF` (#120)
- Safe checks in case of missing area/mask files to activate only AMIP/OMIP runs (#122)
- Minor code cleaning using more pythonic approach (#121)
- Cleaner configuration files (#115)
- New EC24 climatology introduced and removal of RK08 climatology (#116)
- New region definitions, available in EC24 climatology (#116) 

## [v0.1.13]

- Support for python==3.13

## [v0.1.12]

- Allowing for configuration file as dictionary (#106)
- GlobalMean and PerformanceIndices classes introduced (#110, #111)

## [v0.1.11]

- Pinning python<3.13

## [v0.1.10]

- Expand using first year for grdfile and areafile (#100)
- Remove pin on numpy and extend documentation on EC23 climatology (#101)

## [v0.1.9]

- Specify numpy<2.0 to ensure all funcionalities

## [v0.1.8]

- Support for python 3.12 (#97)
- Minor code improvements, plus update docs and benchmarking  (#98)

## [v0.1.7]

- global_mean can plot also values where observation are missing through the `--addnan` option (#95)
- Verbosity level reduced in both global mean and performance indices (#95)
- New colorscale `vlag` for global_mean (#95)

## [v0.1.6]

- Remove support for python 3.8
- Refactor tests so that comparison is element-wise and not file-wise (Allow xesmf>0.8 and refactor the tests #93)
- Simple support for allow running the code on MacOS and pinning of xesmf<0.8 to avoid code slowdown (support for macos #86)
- Matplotlib pinning for solve temporary seaborn bug (Various updates and fixing the issue of matplotlib #89)

## [v0.1.5]

- Specifying output directory as an argument (Support more general output directory #87)

## [v0.1.4]

- Added the `changelog` file
- Better representation of mask file search and loading (#80)
- Fix of global mean temperature computaton (#84)
- Minor EC-Earth4 related fixes

## [v0.1.3]

- New logging facility
- Support for python 3.11

## [v0.1.0]

First version of ECmean4 published on pypi
