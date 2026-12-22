# Satellite-Image-Classification

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vrunm-satellite-classifier.streamlit.app)

- Built an Image Classification model to predict the type of geographical area that is being represented in a satellite image.
- Compared 4 different CNN architectures ie. a custom CNN, InceptionV2,   MobileNetV2 , EfficientNetB3 based on model performance on this dataset.

## Data
This dataset has 4 different classes of satellite images taken from google maps.
The objective is to predict the images into 4 classes: cloudy , desert , green_area , water.

The dataset can be downloaded from [here](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)

## Streamlit app

**App address:** https://vrunm-satellite-classifier.streamlit.app (works once the app is deployed, see [Deploy](#deploy))

Upload an image, or pick one of the examples, and the app returns one of the four classes with a score for each.

### How it works
The app uses **CLIP ViT-B/32** (quantized ONNX, [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32)) as a zero-shot classifier. Nothing is trained on this dataset.

1. Each class has a text description, such as "a satellite image of a forest." Their embeddings are computed once and stored in `model/config.json`.
2. The app downloads only the image encoder, about 90 MB, on first start.
3. An uploaded image is embedded and compared with the four text embeddings. The closest one wins.

The scores shown are relative between the four classes. They are not calibrated probabilities.

### Accuracy
Measured on 1,200 test images (300 per class). The model, file and wording were chosen on 400 other images. Details are in `model/metrics.json`.

| Class      | Recall |
| :---       | :----: |
| Cloudy     | 76%    |
| Desert     | 95%    |
| Green area | 58%    |
| Water      | 86%    |
| **Overall accuracy** | **79%** |

**Limits:** this is much less accurate than the models trained on this dataset below. Green area is often mistaken for water. Any picture gets one of the four classes, even if it is not a satellite image.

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
| `preprocess.py` | Image preprocessing and scoring |
| `evaluate.py` | Compares the zero-shot models and writes `model/` (runs in GitHub Actions) |
| `test_app.py` | Smoke test for the app |
| `training/baseline_cnn.py` | Baseline CNN from notebook 1 |
| `training/mobilenet_v2.py` | MobileNetV2 transfer learning from notebook 2 |

To train the notebook models:
```bash
pip install -r training/requirements.txt
python training/baseline_cnn.py --out baseline.keras
python training/mobilenet_v2.py --out mobilenet.keras
```

## Experiments
These results come from the original notebook work. The MobileNetV2 notebook has no validation split, so its 99% is training accuracy and cannot be compared directly with the test figures above.
#### MobileNetV2:

- The **MobileNetV2** model was initialized with pre-trained ImageNet weights and all the layers were fine-tuned. Training the model with an **Adam optimizer with learning rate of 0.001** for **8 epochs** yielded an **Accuracy of 99.2%**.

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
