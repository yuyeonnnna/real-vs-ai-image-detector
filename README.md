# Real vs AI-Generated Image Detector

A web app that checks whether an uploaded image is a real photo or
AI-generated, with a confidence score. Built as my second-year computing
project (NCC Education Level 5).

## How it works
- **Model:** MobileNetV2 transfer learning — ImageNet-pretrained base
  (frozen) with a custom classification head (Dense 128 → Dropout →
  Dense 64 → Dropout → sigmoid output)
- **Training:** binary cross-entropy, Adam optimizer, early stopping and
  learning-rate reduction on validation loss; images loaded with
  `image_dataset_from_directory` (train / validation / test split)
- **Evaluation:** confusion matrix and classification report (scikit-learn)
- **App:** Flask — upload an image, get "Real Image" or
  "AI Generated Image" with confidence %
- **Database:** MySQL logs every prediction; a history page lists past
  results with thumbnails

## Project structure
- `datapreprocessing.py` — dataset loading and preprocessing
- `model_training.py` / `train.py` — model definition and training
- `evaluation.py` — test-set evaluation, confusion matrix
- `convert_jfif.py` — converts .jfif images to a trainable format
- `app.py` — Flask web app (upload, predict, history)
- `templates/` — index, result and history pages

## Run it locally
Requires Python, TensorFlow, Flask, scikit-learn, Pillow and a local
MySQL server. The trained model file and dataset are not included in
this repo (size) — train your own with `model_training.py` on a
`dataset/train` + `dataset/test` folder split into real / AI classes,
then:

    python app.py

Open http://127.0.0.1:5000 and upload an image.

## Built with
Python, TensorFlow / Keras, Flask, MySQL, scikit-learn, Pillow.
