# Satellite-Image-Classification

Live app: [Satellite Image Classifier](https://satellite-image-classification-lnuzthlmfe2sfygo3c8fd8.streamlit.app/)

- Built an Image Classification model to predict the type of geographical area that is being represented in a satellite image.
- Compared 4 different CNN architectures ie. a custom CNN, InceptionV2,   MobileNetV2 , EfficientNetB3 based on model performance on this dataset.

## Data for the notebooks
The notebooks use a dataset with 4 classes of satellite images, taken from google maps. The app uses a different dataset, described below.
The objective is to predict the images into 4 classes: cloudy , desert , green_area , water.

The dataset can be downloaded from [here](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)

## Streamlit app

- **Map:** search for any place, or browse major rivers, lakes, mountains, deserts, seas, islands, cities and more (from [Natural Earth](https://www.naturalearthdata.com)). The place is outlined on the map. Click the map, and the app classifies the 640 m square around that point from a recent summer Sentinel-2 image.
- **Upload an image:** classify your own tile or one of the examples.
- **Model results:** test metrics and the check on live imagery.
- **Ocean currents:** four views, described below.
- **Wildfire risk:** models' 7-day estimates for most of the world's land except Europe and Russia, described below.

### Ocean currents
| View | What it shows | Source |
| :--- | :--- | :--- |
| GOFLOW: Gulf Stream | Hourly surface currents inferred by a neural network from GOES-East thermal images. **Archived output from 13 April 2023**, not live. | [Lenain et al. (2026), Nature Geoscience](https://doi.org/10.1038/s41561-026-01943-0); [data](https://doi.org/10.5281/zenodo.15815704), CC BY 4.0 |
| Live currents | Current speed and direction around a clicked point, from a numerical model (not GOFLOW). | [Open-Meteo](https://open-meteo.com/) with MeteoFrance SMOC (E.U. Copernicus Marine Service Information). Free tier is [non-commercial only](https://open-meteo.com/en/terms). |
| Regional maps | Currents for the world (75°S to 75°N), India, Europe, Africa or South America from satellite altimetry, a few weeks behind. Blank within 5° of the equator. GOFLOW has no published output for these regions. | NOAA CoastWatch geostrophic currents (experimental) |
| El Niño / La Niña | Sea surface temperature anomaly map and NOAA's relative Oceanic Niño Index. | NOAA OISST v2.1 (CoastWatch ERDDAP) and Climate Prediction Center |

If NOAA CoastWatch is down, the regional maps and the sea temperature map show a saved copy and say so. A [daily GitHub job](.github/workflows/save-ocean.yml) stores it on the `ocean-cache` branch. GitHub can switch off scheduled jobs after 60 days without repository activity; re-enable it from the Actions tab.

The app does not run GOFLOW itself. It displays the authors' published predictions, averaged to a grid of about 4 km, with cloud and land left blank. Their [code](https://github.com/ksr-ocean/goflow) notes that the model transfers poorly to regions far from where it was trained.

### Live Earth
A 3D globe ([CesiumJS](https://cesium.com/platform/cesiumjs/)) that puts these in one view, each with its own switch:

| Layer | What it is |
|---|---|
| Daily satellite picture | NOAA-20 true colour from [NASA GIBS](https://www.earthdata.nasa.gov/engage/open-data-services-software/earthdata-developer-portal/gibs-api), yesterday by default |
| Clouds | Latest infrared from GOES-East, GOES-West and Himawari (nothing frequent over Europe, Africa or much of India) |
| Active fires | NOAA-20 VIIRS heat detections for the chosen day and the next |
| Fire risk forecast | The published models below, computed when switched on |
| Current arrows | Open-Meteo model currents on a sparse worldwide grid |
| Current speed map | NOAA altimetry, or its saved copy |

It is not instant: pictures and detections are hours old. The globe is smooth, with no 3D terrain or buildings.

### Wildfire risk
There is one model per region. The text and table below describe the US model; the others follow.

Gradient-boosted trees estimate, for each cell about 25 km across, the chance that satellites detect a vegetation fire in the next 7 days.

- **Labels:** [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) VIIRS detections.
- **Inputs:** 30 days of [gridMET](https://www.climatologylab.org/gridmet.html) weather and fuel moisture, the season, the location and how often the cell usually has fire in that month.
- **Split by year:** trained on 2012 to 2021, validated on 2022, tested on 2023 to 2025.
- **Views:** past test weeks with the detected fires, and a forecast from the latest weather.

| Tested on 2023 to 2025 | Average precision | ROC AUC | Brier score (lower is better) |
| :--- | :---: | :---: | :---: |
| This model | 0.400 | 0.850 | 0.0695 |
| Usual rate for the cell and month | 0.386 | 0.837 | 0.0704 |
| Fire-weather index (ERC) alone | 0.080 | 0.459 | |

**The model is only slightly better than the usual rate.** Most of what it shows is where and when fires normally happen; recent weather adds a little. Full results are in `model/wildfire_metrics.json`.

**Limits:** not for safety or evacuation decisions. It predicts detected fire, including planned and farm burns, not ignition cause, size or spread. It is inspired by the [NCDP overview](https://ncdp.columbia.edu/ncdp-perspectives/ai-for-wildfires-and-heatwaves/) of AI for wildfires, and is not one of the models named there.

To retrain it, run the **Train wildfire model** workflow from the Actions tab.

#### Outside the contiguous US
The same idea with [NASA POWER](https://power.larc.nasa.gov/) weather and soil wetness on a 0.5° × 0.625° grid. Trained on MERRA-2 weather 2012 to 2022, stopped early on 2023, and tested on 2024 and 2025 with GEOS-IT weather, which is what the app uses. A region is published only if it beats the usual rate on both average precision and Brier score in each test year.

| Region | Average precision: model / usual rate | Brier score: model / usual rate | Published |
| :--- | :---: | :---: | :---: |
| India | 0.761 / 0.740 | 0.1091 / 0.1130 | Yes |
| Africa | 0.878 / 0.867 | 0.0601 / 0.0618 | Yes |
| South America | 0.654 / 0.647 | 0.0890 / 0.0902 | Yes |
| Canada and Alaska | 0.138 / 0.109 | 0.0075 / 0.0078 | Yes |
| Mexico and Central America | 0.759 / 0.747 | 0.0957 / 0.0979 | Yes |
| Australia and Oceania | 0.455 / 0.434 | 0.0520 / 0.0531 | Yes |
| Rest of Asia | 0.608 / 0.587 | 0.0481 / 0.0496 | Yes |
| Russia | 0.269 / 0.278 | 0.0151 / 0.0143 | **No**: worse than the usual rate in 2025 |
| Europe | 0.318 / 0.328 | 0.0416 / 0.0402 | **No**: worse than the usual rate in 2025 |

Antarctica and Greenland have no model. The margins are small: these maps mostly show where and when fires usually happen. Many detections are farm or savanna burning, not wildfire. To retrain, run the **Train global fire models** workflow.

### Model
MobileNetV2, pretrained on ImageNet and fine-tuned on [EuroSAT](https://github.com/phelber/EuroSAT) RGB (Sentinel-2, 64×64 pixels, 10 classes): annual crop, forest, herbaceous vegetation, highway, industrial, pasture, permanent crop, residential, river, sea or lake.

| Measure | Result |
| :--- | :---: |
| Accuracy on 5,400 EuroSAT test tiles (TorchGeo spatial split) | **94.4%** |
| Hand-picked places on the live map path | **15 of 20** |

The weakest classes are pasture (69% recall) and permanent crop (65% precision). Full results are in `model/landcover_metrics.json` and `model/map_check.json`.

**Limits**
- The 20 places are a sanity check, not an accuracy estimate. The first run scored 12; choosing clear summer scenes raised it to 15, so the same places guided that change.
- Wrong answers can have very high scores. For example, textured water on Lake Geneva has been labelled herbaceous vegetation at 99.7%.
- The training imagery is European. Deserts, snow, clouds and other landscapes get one of the 10 labels anyway.
- It labels one square at a time. It does not map land cover per pixel.

### Services used
- Imagery: [Earth Search](https://earth-search.aws.element84.com/v1) by Element84. Contains modified Copernicus Sentinel data.
- Search: OpenStreetMap Nominatim, under its [usage policy](https://operations.osmfoundation.org/policies/nominatim/) (at most one request per second, light use only).
- Map tiles: © OpenStreetMap contributors.

### Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy
The app runs on Streamlit Community Cloud at https://satellite-image-classification-lnuzthlmfe2sfygo3c8fd8.streamlit.app/ from `app.py` on `main`.

To deploy your own copy, create an app at [share.streamlit.io](https://share.streamlit.io) with the repository, branch `main`, main file `app.py` and Python 3.12 (under Advanced settings). No secrets are needed.

## Code

| Path | What it does |
| :--- | :--- |
| `app.py` | Streamlit app |
| `landcover.py` | Classes and preprocessing, shared by training and the app |
| `satellite.py` | Finds and reads Sentinel-2 imagery |
| `geocode.py` | Place search |
| `ocean_page.py`, `currents.py` | Ocean currents page and its data sources |
| `ocean_data/goflow_gulfstream.npz` | GOFLOW output shown in the app |
| `training/make_currents.py` | Builds that file from the Zenodo download |
| `wildfire.py`, `wildfire_page.py` | Wildfire features and page |
| `training/train_fire.py` | Trains, evaluates and exports the wildfire model |
| `global_fire.py`, `regions.py` | Features and regions for the models outside the US |
| `training/train_fire_global.py` | Trains and gates those models |
| `training/train.py` | Trains, evaluates and exports the model |
| `training/map_check.py` | Checks the model on live imagery |
| `training/make_examples.py` | Picks the example images |
| `test_landcover.py`, `test_app.py`, `e2e_test.py` | Preprocessing, app and browser tests |
| `training/baseline_cnn.py` | Baseline CNN from notebook 1 |
| `training/mobilenet_v2.py` | MobileNetV2 transfer learning from notebook 2 |

To retrain the app model, run the **Train land cover model** workflow from the Actions tab.

To train the notebook models:
```bash
pip install -r training/requirements.txt
python training/baseline_cnn.py --out baseline.keras
python training/mobilenet_v2.py --out mobilenet.keras
```

## Experiments
These results come from the original notebook work on a separate four-class dataset. The MobileNetV2 notebook has no validation split, so its 99% is training accuracy.
#### MobileNetV2:

- The **MobileNetV2** model was initialized with pre-trained ImageNet weights and only the two dense layers were trained. The committed notebook uses an **Adam optimizer** for **30 epochs** and reaches about **99.9% training accuracy**.

#### Custom CNN:

- A baseline was created using a custom CNN model with 2 convolution layers and 3 dense layers. A **kernel of size 3 x 3** was used for all the convolution layers. A dropout layer was used with dropout rate 0.1 .Training the model with an **Adam optimizer with learning rate of 0.001** for 5 epochs yielded an accuracy of 90%.

#### InceptionV2:

- The **InceptionV2** model was initialized with pre-trained ImageNet weights. Only the Dense layers were fine-tuned. Training the model with an **Adam optimizer with learning rate of 0.001** for **5 epochs** yielded an **Accuracy of 88.92%.**

#### EfficientNetB3:

- The **EfficientNetB3** model was initialized with pre-trained ImageNet weights and all the layers were fine-tuned. Training the model with an **Adam optimizer with learning rate of 0.001** for **5 epochs** yielded an **Accuracy of 86.72%**

| Model       | Accuracy    | 
| :---        |    :----:   |  
| Baseline CNN    | 90%      |
| Mobilenetv2     | 99%      | 
| InceptionV2     | 88%      |
