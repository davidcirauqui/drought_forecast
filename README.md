# Study of the 2022-2024 drought episode in Catalonia

🚧 Project under construction

I monitor and map the drought episode that affected parts of the Mediterranean during the 2022-2024 summer seasons, by using satellite and weather data. The main final goal is to train a model that is able to predict similar episodes in the future. 

To this end, I am focusing on the following data:
- **Study area:** I focus on the Baix Empordà area, which has many types of vegetation
- **Period:** 2017–2025, with monthly measures. NDMI/NDVI anomalies are computed against 2017–2021 (due to a lack of more data), and the climatic reference for SPI is computed from ERA5-Land 1991–2020 data
- **Sources:** Sentinel-2 L2A, ERA5-Land monthly means (CDS), Copernicus DEM GLO-30, ESA WorldCover 2021 

Everything is stored in one Zarr cube (`data/processed/cube.zarr`) with 105 months, the dynamic variables, the static layers (terrain, land cover) and the derived variables (anomalies, SPI-3/6/12, valid-observation mask, irrigation mask).


## Results obtained so far

### 1. Monitoring (notebook 02)
- Usually-irrigated fields did not stay wet during the drought, possibly due to watering restrictions.
- NDMI anomalies lead NDVI anomalies (vegetation loses water before it loses greenness)

### 3. Forecasting NDMI anomalies 1–3 months ahead (notebooks 03–04)
- LightGBM is trained under two weather settings, 'past' (only the observed weather is available, as in a real forecast) and 'perfect (the observed weather of the coming months given as well, as an upper bound of what a model with a perfect seasonal forecast could do)
- Damped persistence is found to be the best baseline
- LGBM does not beat damped persistence. 
- SHAP shows that LGBM is actually using some of the features, so LGBM is not damped persistence.
- Temporal cross-validation shows that the considered features do not add any robust signal, neither in the drought period nor on the normal years.
- Perfect weather does not help either

## Conclusions so far
With the available data (43 training months), the predictable part of the monthly NDMI anomaly is only its own damped persistence.

## Repository structure

    notebooks/
      01_build_cube.ipynb          download and assemble the Zarr cube; derived variables
      02_monitoring_eda.ipynb      anomaly maps, SPI, NDMI–NDVI lag, irrigated vs rainfed
      03_dataset_splits.ipynb      samples, time split, land mask, spatial holdout,
                                   normalisation stats, pixel sampling, feature tables
      04_baselines_lightgbm.ipynb  baselines, LightGBM, SHAP, leave-one-year-out CV
    src/
      sentinel2.py, era5.py, static_layers.py   data access
      grid.py, indices.py, features.py          regridding, anomalies, SPI, terrain features
      dataset.py                                samples, splits, masks, feature tables, CV folds
      metrics.py, models.py, explain.py         metrics and skill, LightGBM, grouped SHAP
    tests/                                      pytest checks (splits, masks, metrics, SHAP grouping)
    data/processed/                             Zarr cube, Parquet feature tables, normalisation stats

The notebooks run top to bottom, in order. Shared logic lives in `src/`, not in the notebooks.


## Setup
You will first need to create a [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) account and register an OAuth client to get a `client_id` / `client_secret` pair, in order to access Sentinel-2 data through SentinelHub. The first time you run `01_build_cube.ipynb`, the configuration cell will prompt for your `client_id` and `client_secret` (via `getpass`, so they are not stored in the notebook), and save the SentinelHub profile locally.

ERA5-Land data is downloaded from the [Climate Data Store](https://cds.climate.copernicus.eu/): create an account, accept the ERA5-Land licence, and save your API key in `~/.cdsapirc` as described in the [CDS API instructions](https://cds.climate.copernicus.eu/how-to-api). The Copernicus DEM and ESA WorldCover are public Cloud-Optimised GeoTIFFs and need no account.

Once downloaded, all data is cached in `data/raw/` and read from disk on l

Create the environment (Python 3.12, pinned versions in `environment.yml`) and install `src/` as a package, so that the notebooks can import it:

    conda env create -f environment.yml
    conda activate drought
    pip install -e .

Run the tests with `pytest`.



