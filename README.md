# plantsetu
Machine Learning based plant disease detector using CNN
A deep-learning project that classifies plant leaf images into 38 disease and healthy-leaf categories using transfer learning with EfficientNetB0. The project is implemented in a Jupyter Notebook and is designed to run in Google Colab.
#Overview
Plant diseases can affect crop quality and agricultural productivity. This project uses a convolutional neural network based on EfficientNetB0 to identify the class associated with an input leaf image.

The notebook covers dataset preparation, image augmentation, model construction, evaluation, and single-image prediction. It displays the uploaded leaf image together with the predicted class and the model's confidence score.
Note: This is an image-classification project and should be treated as an assistive prediction tool, not as a substitute for expert agricultural diagnosis.

Key Features
- Classifies leaf images into 38 plant disease/healthy categories.
- Uses ImageNet-pretrained EfficientNetB0 for transfer learning.
- Resizes input images to 224 × 224 pixels.
- Applies data augmentation to training images.
- Uses categorical cross-entropy with label smoothing.
- Uses AdamW optimization.
- Includes model checkpointing, early stopping, and learning-rate reduction callbacks.
- Reports validation accuracy, precision, recall, and loss.
- Generates a classification report and confusion matrix.
- Predicts the class and confidence score for an uploaded leaf image.
Model and Workflow
The notebook follows this workflow:
1. Mount Google Drive in Google Colab.
2. Extract the dataset archive.
3. Verify the training and validation folders and their class names.
4. Load and preprocess images using ImageDataGenerator.
5. Apply augmentation to the training data.
6. Load the ImageNet-pretrained EfficientNetB0 base model without its classification head.
7. Add a custom classification head.
8. Compile the model and configure training callbacks.
9. Load the saved best-model checkpoint for evaluation.
10. Evaluate the model and generate classification metrics.
11. Save the final model and predict the class of an uploaded image.
Architecture
The implemented model uses the following layers:
Input Image (224 × 224 × 3)
          |
          v
EfficientNetB0 (ImageNet pretrained, include_top=False)
          |
          v
Global Average Pooling 2D
          |
          v
Batch Normalization
          |
          v
Dropout (0.4)
          |
          v
Dense (512 units, Swish activation)
          |
          v
Dropout (0.3)
          |
          v
Dense (38 units, Softmax activation)
          |
          v
Predicted Class
The notebook initially freezes the EfficientNetB0 feature extractor and defines a fine-tuning stage that makes the last 50 base-model layers trainable. The training calls in the supplied notebook are currently disabled with if False; the notebook loads an existing best_model.keras checkpoint for evaluation and prediction. Therefore, the reported metrics below describe that loaded checkpoint, not a training run reproducibly completed by executing the notebook from top to bottom.
Dataset
The notebook uses a PlantVillage-style directory dataset containing 38 classes.
Split	Number of images
Training	43,444
Validation	10,861
Total	54,305


The notebook checks that the training and validation folders contain the same class names.
Supported classes
The 38 categories cover the following plants and conditions:
- Apple: Apple scab, Black rot, Cedar apple rust, Healthy
- Blueberry: Healthy
- Cherry: Powdery mildew, Healthy
- Corn (maize): Cercospora leaf spot / Gray leaf spot, Common rust, Northern Leaf Blight, Healthy
- Grape: Black rot, Esca (Black Measles), Leaf blight (Isariopsis Leaf Spot), Healthy
- Orange: Huanglongbing (Citrus greening)
- Peach: Bacterial spot, Healthy
- Pepper (bell): Bacterial spot, Healthy
- Potato: Early blight, Late blight, Healthy
- Raspberry: Healthy
- Soybean: Healthy
- Squash: Powdery mildew
- Strawberry: Leaf scorch, Healthy
- Tomato: Bacterial spot, Early blight, Late blight, Leaf Mold, Septoria leaf spot, Spider mites (Two-spotted spider mite), Target Spot, Tomato Yellow Leaf Curl Virus, Tomato mosaic virus, Healthy
Expected dataset layout
The notebook expects the extracted dataset to contain train and val directories, each with one subdirectory per class:
PlantVillage/
├── train/
│   ├── Apple___Apple_scab/
│   ├── Apple___Black_rot/
│   └── ... (remaining class folders)
└── val/
    ├── Apple___Apple_scab/
    ├── Apple___Black_rot/
    └── ... (remaining class folders)
The archive is expected at:
Google Drive/
└── MyDrive/
    └── PlantDiseaseDetection/
        └── dataset.zip
The notebook extracts the archive under /content and expects the resulting folders at /content/PlantVillage/train and /content/PlantVillage/val. If your archive has a different internal folder structure, update the paths in the notebook accordingly.
Technologies Used
- Python — project implementation
- TensorFlow / Keras — deep-learning model and image pipeline
- EfficientNetB0 — pretrained image feature extractor
- NumPy and Pandas — data handling
- Matplotlib and Seaborn — image and evaluation visualizations
- Scikit-learn — classification report and confusion matrix
- Google Colab — notebook execution and Google Drive integration
Configuration
The main configuration values used in the notebook are:
Parameter	Value
Input image size	224 × 224
Batch size	16
Number of classes	38
Stage 1 epoch setting	10
Stage 2 epoch setting	20
Random seed	42
Initial learning rate	0.001
Fine-tuning learning rate	0.00001
Optimizer	AdamW
Weight decay	0.00001
Loss	Categorical cross-entropy with label smoothing (0.1)


Training augmentation includes rotation, width and height shifts, zoom, shear, horizontal flipping, and brightness variation. Validation images use the EfficientNet preprocessing function without training augmentation.
Evaluation Results
The supplied notebook reports the following metrics when evaluating the loaded best_model.keras checkpoint on the validation generator:
Metric	Reported result
Validation accuracy	97.23%
Validation loss	0.8609
Precision	98.47%
Recall	94.56%


The notebook also generates:
- A per-class precision, recall, and F1-score classification report.
- A confusion matrix to inspect correct and incorrect class predictions.
Reproducibility note: These are the values recorded in the supplied notebook. They may differ if the dataset, checkpoint, preprocessing, or execution environment changes. The notebook does not include a completed active training run because its model.fit() cells are disabled.
Getting Started
1. Upload the notebook to Google Colab.
2. Upload dataset.zip to the PlantDiseaseDetection folder in your Google Drive.
3. Make sure the archive contains the expected train and val directory structure.
4. Run the notebook cells in order to mount Drive, extract and verify the dataset, and build the data generators and model.
5. Ensure that the best_model.keras checkpoint exists at the path configured in the notebook before running the evaluation and prediction cells.
6. Use the upload cell near the end of the notebook to upload a leaf image and view the prediction.
