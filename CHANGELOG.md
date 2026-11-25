# Changelog

All notable changes to ecmean will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)

## [Unreleased]

Unreleased is the current development version, which is currently lying in `main` branch.

Added
- New `--tool CDO` option (`tool="CDO"` in the API) for the performance indices: horizontal interpolation with CDO weights through `smmregrid` (`skipna=True`), as an alternative to the default xESMF. The CDO interpolator uses the same preprocessed grid field, variable selection and method choice as the ESMF one (bilinear, nearest neighbour on unstructured and gaussian reduced grids), including the per-field weights of fields not on the inifiles grid (#182); results with the default ESMF tool are unchanged. Requires CDO >= 2.6.2 and `smmregrid >= 0.2.0` (#124)
- CDO interpolator: nearest neighbour also on oceanic grids with placeholder cells, as ESMF. The CICE `siconc` files of CESM2, NorESM2 and SAM0-UNICON have fill values (9.97e36) as lon/lat on land cells, so ESMF used nearest neighbour and CDO bilinear, giving >10% PI differences at the ice edge (#124)

Changed
- Interpolation moved to `libs/interpolators.py` (`ESMFInterpolator`, `CDOInterpolator`, `InterpolatorFactory`, together with `mask_coincident_cells`, `mask_invalid_cells`): `Supporter` exposes `atminterpolator`/`oceinterpolator` instead of `atmfix`/`atmremap`/`ocefix`/`oceremap`, and `Supporter.get_interp()` returns an interpolator instead of a `(fix, remap)` tuple (breaking for code using these `Supporter` attributes) (#124)
- ruff `target-version` set to `py310`, matching the minimum supported Python: with `py314` the formatter rewrote `except (A, B):` in the PEP 758 form that does not compile on older interpreters (#124)

## [v0.3.1]

*IMPORTANT*:
1. GM references `rsns` and `rlns` (EC26-CMIP/HIST/PDAY) move from the Wild (2020) scalars (160 / -56 W/m2) to CERES-EBAF 4.2.1 (about +3.6 / +3.8 W/m2) (#172)
2. The offline tools `utils/reference-create.py` and `utils/clim-create.py` use complete years only, so the CERES-derived EC26 global-mean references change (regional annual means and std of shortwave fluxes, `year1` becomes 2001) (#175)
3. PIs of fields on a grid other than the inifiles one get their own interpolation weights: PIs that were NaN become finite (e.g. UKESM1-0-LL `tauv`, `ua`, `va`; NorESM2 `siconc`) and fields on a shifted grid change value (e.g. UKESM1-0-LL `tauu`, global PI 5.38 -> 4.73) (#182)
4. PI climatologies EC26-CMIP (47 models instead of 15), EC26-HIST (47 instead of 12) and EC26-CMIP-HR (11 instead of 10) are regenerated: the relative PIs of every run change (#184)

Changed
- GM references EC26-CMIP/HIST/PDAY: `rsns` and `rlns` come from CERES-EBAF 4.2.1 instead of Wild (2020), with regional/seasonal values, `std` and reference period; `hfss`, `hfls`, `net_sfc`, `net_sfc_nosn` stay on Wild (2020) (#172)
- `utils/cmip6-clim-evaluate.py`: wider CMIP6 and HighResMIP model lists (all esgpull models with at least 5 PIs over 1985-2014 and a land-sea mask; HadGEM3-GC31-HM added, EC-Earth3P-HR on `r2i1p2f1`, models without land-sea mask or with partial data kept only for the PIs they can provide). Three rules decide which PIs enter the average: (1) known data errors, listed in `CMIP6_EXCLUDE` and `HIGHRESMIP_EXCLUDE`; (2) incomplete period (less than 24 of 30 years); (3) outliers above the upper whisker of the boxplot of log10(PI), replacing the hand-picked bias exclusions. Climatology files list models without a valid PI in a new `missing` entry next to `excluded`; docs tables updated (#184)

Fixed
- Performance indices no longer fail for fields on a grid different from the inifiles one (staggered winds/stresses of HadGEM3/UKESM/ACCESS, CICE sea ice of NorESM2/CMCC): `Supporter.get_interp()` computes new weights from the field coordinates (#182)
- `Supporter.get_interp()` never builds weights from invalid coordinates (non-finite, |lat| > 90, lon outside [-360, 720]): a field with the inifiles shape uses the inifiles weights, any other gets a NaN PI with an error. Fixes the garbage PIs of HadGEM3-GC31-HH and CMCC-CM2-VHR4 `siconc` introduced by #182 (#185)
- Ocean fields with fill-value coordinates only where their data are missing too are masked (`support.mask_invalid_cells`) instead of failing; restores NorESM2-LM/MM `siconc` (#187)
- `open_input_files()` no longer fails on files whose bounds or coordinates differ by rounding (new fixers `ncfixers.drop_bounds` and `ncfixers.align_coords`, applied only when needed); restores `net_sfc` for CESM2, CESM2-FV2 and CESM2-WACCM-FV2 (#181)
- Interface-file formulas accept again variable names starting with a digit (e.g. `derived: '2t'`), broken by the formula parser rewrite (#179)
- Importing ecmean no longer switches matplotlib to the `Agg` backend; only the CLIs do (#174)
- GM references EC26-CMIP/HIST/PDAY: `clt` dataset label is `CERES EBAF`, values unchanged (#176)
- `xesmf>=0.8` is required (environment files, `pyproject.toml`, `pypi-test` workflow, docs): without it the solver on Python 3.14/3.15 fell back to xesmf 0.6.0, which fails on current `esmpy` (#186)
- `utils/reference-create.py`: new `--variables` option to recompute only some variables (#175) and no longer fails on names that are not valid formula tokens (e.g. `2t`) (#172)
- CI coverage job installs the `tests` extra (`statsmodels`) so `tests/test_utils_reference.py` runs (#175)
- `utils/config_benchmark.yml` points to the esgpull archive (#184); `LICENSE` copyright placeholder filled in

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
