# Satellite-Image-Classification

Live app: [Satellite Image Classifier](https://satellite-image-classification-lnuzthlmfe2sfygo3c8fd8.streamlit.app/)

A web GIS application for exploring public Earth observation data. A 3D globe layers satellite imagery, fire detections, fire risk forecasts and ocean currents. Other pages classify land cover from Sentinel-2 imagery, map ocean conditions and show each model's test results. It started as a satellite image classification project, and the [early experiments](#early-experiments) are at the end of this page.

![The 3D globe with the daily satellite picture, active fires and ocean currents](docs/globe.png)

*The Live Earth page, captured on 26 December 2026.*

## Features

- **3D globe** (CesiumJS) with layers you can switch on and off, and satellite pictures and fire detections for the past 60 days
- **Street level access:** an OpenStreetMap layer, with a click through to Google Street View
- **Land cover classification** of a Sentinel-2 image at any point you click, where a clear scene exists
- **Ocean currents** and sea surface temperature anomaly maps
- **Wildfire risk:** the modelled chance of a detected fire in the next 7 days, for the published regions
- **Open data and tested models:** no secrets or API keys needed to run it

## Short walkthrough

Use these steps to show the app to someone who works with GIS. Pick each page under **Area** in the sidebar. The fire risk forecast takes a minute or two to load, so turn it on before you present.

1. Open **Live Earth**. Drag to spin the globe, scroll to zoom, and switch **Clouds (infrared, latest)** on and off.
2. Turn on **Add the fire risk forecast (takes a minute or two)**. You can then view fire risk and fire detections together. It isn't a test of the forecast, because they cover different dates (step 6 does that comparison).
3. For street level, go back to **Live Earth**, switch on **Street map**, switch off **Current speed map** and **Fire risk forecast**, then zoom in until a city's streets show. Click a street and follow **Open Street View here**.
4. Open **Map**, search for "Black Forest", and click a wooded area. The app downloads a Sentinel-2 image of the 640 m square around your click and names its land cover.
5. Open **Ocean currents**, choose **Live currents**, and click the sea to see the speed and direction of the current there. **Regional maps** also shows currents worked out from sea surface height.
6. Open **Wildfire risk**, choose **Past weeks**, and switch on **Show where satellites then detected fire (blue)** to compare a prediction with what happened.

A short way to explain it is "public Earth observation data in a browser, with machine learning models for land cover and fire risk, and each model's test results shown in the app".

## Pages

| Page | What you do | What you see | Kind of data |
|---|---|---|---|
| **Live Earth** | Spin the globe and switch layers | Imagery, clouds, fires, fire risk and currents | Observed, modelled and forecast |
| **Map** | Find a place and click | One land cover label for that square | Model result on observed imagery |
| **Upload an image** | Upload a tile or pick an example | One land cover label | Model result |
| **Model results** | Read | Test scores, confusion matrix and a check on live imagery | Model evaluation |
| **Ocean currents** | Pick a view | Current speed and direction, or sea temperature | Modelled and derived from observations |
| **Wildfire risk** | Pick a region and week | Chance of a detected fire in 7 days | Forecast |

## Live Earth

Live Earth is a 3D globe built with [CesiumJS](https://cesium.com/platform/cesiumjs/). A NASA Blue Marble image is the base layer, and the box at the top left switches the other layers.

| Switch | What it shows | On at start |
|---|---|:---:|
| **Daily satellite picture** | NOAA-20 VIIRS true colour from [NASA GIBS](https://www.earthdata.nasa.gov/engage/open-data-services-software/earthdata-developer-portal/gibs-api) | Yes |
| **Clouds (infrared, latest)** | Infrared images from GOES-East, GOES-West and Himawari | No |
| **Active fires** | NOAA-20 VIIRS 375 m heat detections for the chosen day and the next | Yes |
| **Fire risk forecast** | The [wildfire models](#wildfire-risk). The switch appears after you turn on the forecast above the globe | Yes |
| **Live current arrows** | Open-Meteo model currents | Yes |
| **Current speed map** | NOAA AOML currents from satellite altimetry, or a saved copy | Yes |
| **Street map** | [OpenStreetMap](https://www.openstreetmap.org/copyright) streets and place names, covering the satellite picture | No |

For street level photos, switch on **Street map**, zoom in, click a street and follow **Open Street View here**. It opens Google Street View in a new tab, with no API key. The photos are not live, and many places have none.

**The layers don't all show the same time.** The date picker goes back up to 60 days (the default is yesterday, UTC) and changes only the satellite picture and the fires. The other layers behave as follows:

- Clouds are the latest images available.
- Arrows are the model's current values.
- The speed map is about a day old.
- Fire risk covers the 7 days after the newest weather data.

Keep these points in mind when you read the globe:

- It is not instant. Pictures and fire detections are hours old.
- Today's picture has gaps until the satellite has passed. The frequent cloud images cover the Americas and the Asia Pacific region, and they don't cover Europe, Africa or much of India.
- Fire dots are heat detections, so they include farm burns and industry. The dots have a fixed size, so they merge when you zoom out and don't show burned area.
- Arrows are on a sparse grid, every 12° of latitude and 15° of longitude from 60°S to 60°N. Their length is exaggerated, and arrows slower than 0.3 m/s are light blue.
- The arrows and the speed map can disagree. The arrows come from a numerical model that includes tides, and the speed map is calculated from sea surface height.
- Unlike Google Earth, the globe has no terrain, 3D buildings or place search, and a click gives only the Street View link.

## Land cover

On the **Map** page you can search for a place, or browse rivers, lakes, mountains, deserts, seas, islands, cities and more from [Natural Earth](https://www.naturalearthdata.com). The place is outlined on the map. When you click, the app does the following:

1. It searches Sentinel-2 L2A for scenes under 20% cloud from the latest May to September season. The season is winter in the Southern Hemisphere.
2. It cuts a 64 × 64 pixel chip (640 m on each side at 10 m) in the scene's UTM grid, and skips chips with cloud, shadow, snow or missing data.
3. The model gives the whole chip one of 10 labels: annual crop, forest, herbaceous vegetation, highway, industrial, pasture, permanent crop, residential, river, or sea or lake.

The app doesn't produce a per pixel land cover map. **Upload an image** accepts JPG and PNG files and resizes them to 64 × 64 pixels. It doesn't read GeoTIFF or any georeferencing.

### Model and test results

The model is MobileNetV2, pretrained on ImageNet and then trained further on [EuroSAT](https://github.com/phelber/EuroSAT) RGB images from Sentinel-2.

| Measure | Result |
| :--- | :---: |
| Accuracy on 5,400 EuroSAT test tiles (TorchGeo spatial split) | **94.4%** |
| Hand-picked places on the live map | **15 of 20** |

The weakest classes are pasture (69% recall) and permanent crop (65% precision). Full results are in `model/landcover_metrics.json` and `model/map_check.json`.

- The 20 places are a quick check and don't estimate accuracy. The first run scored 12, and choosing clear summer scenes raised it to 15, so the same places guided the change.
- Wrong answers can have very high scores. For example, textured water on Lake Geneva has been labelled herbaceous vegetation at 99.7%.
- The training imagery is European. Deserts, snow, clouds and other unfamiliar landscapes still get one of the 10 labels.

## Ocean currents

| View | What it shows | Source |
| :--- | :--- | :--- |
| **GOFLOW: Gulf Stream** | Hourly surface currents that a neural network inferred from GOES-East thermal images, with a time slider. **Archived output from 13 April 2023**, not live | [Lenain et al. (2026), Nature Geoscience](https://doi.org/10.1038/s41561-026-01943-0), [data](https://doi.org/10.5281/zenodo.15815704), CC BY 4.0 |
| **Live currents** | Speed and direction around a clicked point, on a 5 × 5 grid spaced 0.3° apart. A numerical model, not GOFLOW | [Open-Meteo](https://open-meteo.com/) with MeteoFrance SMOC (E.U. Copernicus Marine Service Information). The free tier is [for non-commercial use](https://open-meteo.com/en/terms) |
| **Regional maps** | Currents for the world, India, Europe, Africa or South America from satellite altimetry, updated daily, between 65°S and 65°N | [NOAA AOML](https://cwcgom.aoml.noaa.gov/erddap/info/miamicurrents/index.html) near real time geostrophic currents |
| **El Niño / La Niña** | Sea surface temperature anomaly map (the difference from normal), NOAA's relative Oceanic Niño Index and a ten year chart | NOAA Coral Reef Watch from [PacIOOS](https://pae-paha.pacioos.hawaii.edu/erddap/info/dhw_5km/index.html), and NOAA Climate Prediction Center |

The regional maps are geostrophic currents, which are calculated from the slope of the sea surface. They leave out wind and tidal flow, are poor near coasts, and are blank within 5° of the equator.

The app doesn't run GOFLOW itself. It shows the authors' published predictions, averaged to a grid of about 4 km, with cloud and land left blank. Their [code](https://github.com/ksr-ocean/goflow) notes that the model transfers poorly to regions far from where it was trained.

A [daily GitHub job](.github/workflows/save-ocean.yml) is set up to store a copy of these maps on the `ocean-cache` branch. If a data server is down, the regional maps and the sea temperature map show that copy and say so. If no copy has been saved, those maps are unavailable until the server is back, and the globe has no speed map. GitHub can switch off scheduled jobs after 60 days without repository activity, and you can turn the job on again from the Actions tab.

None of the current data is for navigation.

## Wildfire risk

The models estimate, for each grid cell about 25 km across, the chance that satellites detect a vegetation fire in the next 7 days. Choose a region, then **Past weeks** (stored test predictions, with the option to show detected fires) or **Latest forecast**.

**Don't use these maps for safety or evacuation decisions.** The models predict detected fire, including planned and farm burns. They don't predict ignition cause, size or spread.

All models are gradient boosted decision trees trained on [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) VIIRS detections from the Suomi NPP satellite. Their inputs are 30 days of weather, the season, the location, and how often the cell usually has fire in that month. The project was inspired by the [NCDP overview](https://ncdp.columbia.edu/ncdp-perspectives/ai-for-wildfires-and-heatwaves/) of AI for wildfires, and it is not one of the models named there.

When you compare maps, check the colour legend. Cells under 2% are not coloured. The United States page and the globe use a scale that tops out at 60%, but each other regional page has its own maximum, so the same colour can mean a different chance on different pages.

Read the scores below against the "usual rate", which is a simple guess from how often the cell had fire in that month in past years. Average precision measures how well fire cells are ranked above other cells, and higher is better. The Brier score measures the error of the probabilities, and lower is better.

### Contiguous United States

The weather and fuel moisture come from [gridMET](https://www.climatologylab.org/gridmet.html). The model was trained on 2012 to 2021, validated on 2022 and tested on 2023 to 2025.

| Tested on 2023 to 2025 | Average precision | ROC AUC | Brier score |
| :--- | :---: | :---: | :---: |
| This model | 0.400 | 0.850 | 0.0695 |
| Usual rate for the cell and month | 0.386 | 0.837 | 0.0704 |
| Fire weather index (ERC) alone | 0.080 | 0.459 | |

**The model is only slightly better than the usual rate.** The maps mostly show where and when fires normally happen, and recent weather adds a little. Full results are in `model/wildfire_metrics.json`.

### Other regions

The other models use [NASA POWER](https://power.larc.nasa.gov/) weather and soil wetness. The weather grid is 0.5° × 0.625°, which is coarser than the 0.25° prediction cells. They were trained on MERRA-2 weather from 2012 to 2022, stopped early on 2023, and tested on 2024 and 2025 with GEOS-IT weather, which is what the app uses. A region is published only if it beats the usual rate on both average precision and Brier score in each test year.

| Region | Average precision: model / usual rate | Brier score: model / usual rate | Published |
| :--- | :---: | :---: | :---: |
| India | 0.761 / 0.740 | 0.1091 / 0.1130 | Yes |
| Africa | 0.878 / 0.867 | 0.0601 / 0.0618 | Yes |
| South America | 0.654 / 0.647 | 0.0890 / 0.0902 | Yes |
| Canada and Alaska | 0.138 / 0.109 | 0.0075 / 0.0078 | Yes |
| Mexico and Central America | 0.759 / 0.747 | 0.0957 / 0.0979 | Yes |
| Australia and Oceania | 0.455 / 0.434 | 0.0520 / 0.0531 | Yes |
| Rest of Asia | 0.608 / 0.587 | 0.0481 / 0.0496 | Yes |
| Russia | 0.269 / 0.278 | 0.0151 / 0.0143 | **No**, worse than the usual rate in 2025 |
| Europe | 0.318 / 0.328 | 0.0416 / 0.0402 | **No**, worse than the usual rate in 2025 |

Antarctica and Greenland have no model. The margins over the usual rate are small, and many detections are farm or savanna burning.

## Data reference

Place searches and map clicks use latitude and longitude. The flat maps and the NASA tiles are in Web Mercator (EPSG:3857). The app draws its own current and fire grids from latitude and longitude bounds. It doesn't export layers as files.

| Data | Source | Form | Detail | Time | Coverage |
|---|---|---|---|---|---|
| Street map | OpenStreetMap | Raster tiles | Up to zoom level 19 | Current OpenStreetMap data | Global |
| Satellite picture, clouds | NASA GIBS | Raster tiles | Up to zoom level 9 (picture) and 6 (clouds) | Daily picture, latest clouds | Global picture, clouds from three geostationary satellites |
| GOFLOW currents | Lenain et al. (2026) | Grid | About 4 km | Hourly, 13 April 2023 (archived) | Gulf Stream |
| Active fires | NASA GIBS and FIRMS | Raster (WMS) | 375 m detections | Chosen day and next | Global |
| Land cover imagery | Sentinel-2 L2A via [Earth Search](https://earth-search.aws.element84.com/v1) | Raster (STAC search) | 10 m | May to September | Where a clear scene exists |
| Fire risk, United States | This project | Grid | 0.25° | 7 days after the newest weather data, or past test weeks | Contiguous US |
| Fire risk, elsewhere | This project | Grid | 0.25° cells | 7 days after the newest weather data, or past test weeks | Published regions above |
| Live currents | Open-Meteo | Points (vectors) | Model of about 8 km | Current model time | Sea |
| Altimetry currents | NOAA AOML | Grid | 0.2° regions, 0.8° world | About a day behind | 65°S to 65°N, not near the equator |
| Sea temperature anomaly | NOAA Coral Reef Watch via PacIOOS | Grid | 1° | Latest available | 60°S to 60°N |
| Place outlines | Natural Earth, OpenStreetMap | Vector | Varies | Static or search time | Global |

Imagery contains modified Copernicus Sentinel data. Place search uses OpenStreetMap Nominatim under its [usage policy](https://operations.osmfoundation.org/policies/nominatim/) (at most one request per second, light use only). Map tiles are © OpenStreetMap contributors, under the [tile usage policy](https://operations.osmfoundation.org/policies/tiles/).

## Run and deploy

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs on Streamlit Community Cloud from `app.py` on `main`. To deploy your own copy, create an app at [share.streamlit.io](https://share.streamlit.io) with the repository, branch `main`, main file `app.py` and Python 3.12 (under Advanced settings). No secrets are needed.

## Code

```text
app.py                  Streamlit entry point and menu
satapp/
  landcover/
    page.py             Map, Upload an image and Model results pages
    classes.py          Classes and preprocessing, shared with training
    satellite.py        Finds and reads Sentinel-2 imagery
    geocode.py          Place search
    places.py           Natural Earth place list
  ocean/
    page.py             Ocean currents page
    currents.py         Current and sea temperature data sources
  wildfire/
    page.py             Wildfire risk page
    us.py               Weather and features for the US model
    worldwide.py        Weather and features for the other regions
  globe.py              Live Earth page
  regions.py            Region boxes for ocean maps and fire models
  paths.py              Repository root, used to find models and data
training/
  train.py              Trains, tests and exports the land cover model
  map_check.py          Checks that model on live imagery
  make_examples.py      Picks the example images
  train_fire.py         Trains, tests and exports the US wildfire model
  train_fire_global.py  Trains the other regional models and decides which to publish
  make_currents.py      Builds the GOFLOW file from the Zenodo download
  save_ocean.py         Saves copies of the ocean maps
  baseline_cnn.py       Early experiment: custom CNN
  mobilenet_v2.py       Early experiment: MobileNetV2
  data.py               Dataset download for the two experiments
tests/                  Unit tests, app check and browser check
model/                  Exported models and test results
wildfire_data/          Stored test weeks shown in the app
ocean_data/             GOFLOW output shown in the app
examples/               Example tiles for upload
```

To run the tests:

```bash
pip install pytest
python -m pytest          # unit tests
python -m tests.app_check # runs every page against live services
```

To retrain a model, run one of these workflows from the GitHub Actions tab: **Train land cover model**, **Train wildfire model** or **Train global fire models**.

## Early experiments

The project first compared four models on a separate dataset of satellite images from Google Maps with four classes (cloudy, desert, green area and water). You can [download the dataset from Kaggle](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification). The app doesn't use these models. The custom CNN and MobileNetV2 are kept as scripts. The InceptionV2 and EfficientNetB3 results are recorded here, but their code is not in the repository.

| Model | Setup | Accuracy |
| :--- | :--- | :---: |
| Custom CNN | 2 convolution layers (3 × 3 kernels), 3 dense layers, dropout 0.1, Adam at 0.001, 5 epochs | 90% |
| MobileNetV2 | ImageNet weights, only the two dense layers trained, Adam, 30 epochs | 99.9% (training accuracy, no validation split) |
| InceptionV2 | ImageNet weights, only dense layers trained, Adam at 0.001, 5 epochs | 88.92% |
| EfficientNetB3 | ImageNet weights, all layers trained, Adam at 0.001, 5 epochs | 86.72% |

To train the two scripts:

```bash
pip install -r training/requirements.txt
python training/baseline_cnn.py --out baseline.keras
python training/mobilenet_v2.py --out mobilenet.keras
```
