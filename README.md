# Satellite-Image-Classification

The Streamlit app is not deployed yet. See [Deploy](#deploy).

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
Merging to `main` does not create the app. Deploy it once: open the [pre-filled deploy page](https://share.streamlit.io/deploy?repository=vrunm/Satellite-Image-Classification&branch=main&mainModule=app.py), signed in with the GitHub account that owns the repository, and check these values:

- Repository: `vrunm/Satellite-Image-Classification`
- Branch: `main`
- Main file: `app.py`
- App URL: `vrunm-satellite-classifier`
- Python version (under Advanced settings): 3.12

Then click **Deploy**. No secrets are needed.

## Code

| Path | What it does |
| :--- | :--- |
| `app.py` | Streamlit app |
| `landcover.py` | Classes and preprocessing, shared by training and the app |
| `satellite.py` | Finds and reads Sentinel-2 imagery |
| `geocode.py` | Place search |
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
