# Satellite-Image-Classification

Live app: [Satellite Image Classifier](https://vrunm-satellite-classifier.streamlit.app)

- Built an Image Classification model to predict the type of geographical area that is being represented in a satellite image.
- Compared 4 different CNN architectures ie. a custom CNN, InceptionV2,   MobileNetV2 , EfficientNetB3 based on model performance on this dataset.

## Data
This dataset has 4 different classes of satellite images taken from google maps.
The objective is to predict the images into 4 classes: cloudy , desert , green_area , water.

The dataset can be downloaded from [here](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)

## Streamlit app

Upload an image, or pick one of the examples, and the app returns one of the four classes with a score for each.

### How it works
The app uses **MobileNetV2** pretrained on ImageNet, with a new final layer trained on this dataset. The base is frozen.

1. Every image is converted to RGB and resized to 64×64, the smallest size in the dataset, so image size cannot give the class away. Training and the app share this code (`landcover.py`).
2. The model (`model/landcover.onnx`, 9 MB) scales the image up to 224×224 and scores the four classes.

### Accuracy
Exact duplicate images were removed, then the data was split into 3,914 training, 839 validation and 839 test images. Full results are in `model/landcover_metrics.json`.

| Class      | Trained model recall | CLIP zero-shot recall |
| :---       | :----: | :----: |
| Cloudy     | 97.3% | 75.1% |
| Desert     | 99.4% | 98.2% |
| Green area | 99.1% | 60.0% |
| Water      | 98.2% | 87.6% |
| **Overall accuracy** | **98.5%** | **78.9%** |

Both columns use the same 839 test images. CLIP ViT-B/32 with no training was the app's previous model.

**Limits:** each class appears to come from a single source (for example, only the cloudy images are CMYK, and only water and green area are 64×64 originally). The model may rely on differences between sources, so this score does not show how well it works on other imagery. Any picture gets one of the four classes, even if it is not a satellite image.

### Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy
Sign in at [share.streamlit.io](https://share.streamlit.io/deploy?repository=vrunm/Satellite-Image-Classification&branch=main&mainModule=app.py), then set:

- Repository: `vrunm/Satellite-Image-Classification`
- Branch: `main`
- Main file: `app.py`
- App URL: `vrunm-satellite-classifier`
- Python version (under Advanced settings): 3.12

## Code

| Path | What it does |
| :--- | :--- |
| `app.py` | Streamlit app |
| `landcover.py` | Image preprocessing shared by training and the app |
| `training/train.py` | Trains, evaluates and exports the app's model (runs in GitHub Actions) |
| `preprocess.py` | CLIP preprocessing and scoring, used by `evaluate.py` |
| `evaluate.py` | Compares the zero-shot models and writes `model/` (runs in GitHub Actions) |
| `test_landcover.py` | Tests for the preprocessing |
| `test_app.py` | Smoke test for the app |
| `training/baseline_cnn.py` | Baseline CNN from notebook 1 |
| `training/mobilenet_v2.py` | MobileNetV2 transfer learning from notebook 2 |

To retrain the app model, run the **Train land cover model** workflow from the Actions tab. It commits the new model to the branch it ran on.

To train the notebook models:
```bash
pip install -r training/requirements.txt
python training/baseline_cnn.py --out baseline.keras
python training/mobilenet_v2.py --out mobilenet.keras
```

## Experiments
These results come from the original notebook work. The MobileNetV2 notebook has no validation split, so its 99% is training accuracy and cannot be compared directly with the test figures above.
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
