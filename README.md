# 🍎 Fruit Ripeness Detection System

An advanced computer vision application that uses **Deep Learning (MobileNetV3-Small)** and **Vectorized Cosine Similarity** to identify fruits and analyze their ripeness stages in real-time.

## 🚀 How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Application**:
   ```bash
   streamlit run app.py
   ```

3. **Analysis**:
   Upload an image of one or more fruits. The system will automatically detect the objects, isolate them, and perform classification.
   *Note: The first run may take 1-2 minutes to build the identity signatures. Subsequent loads are instantaneous (using the cached `fruit_sigs.pt`).*

---

## 🧠 System Architecture & Algorithm

The system uses a hybrid approach combining **Convolutional Neural Networks (CNN)** and **K-Nearest Neighbors (KNN)** to achieve high precision with a limited dataset.

### 1. The Model: MobileNetV3-Small
We use the **MobileNetV3-Small** architecture, leveraging transfer learning from ImageNet. 
- **Backbone**: Efficient feature extraction at a fraction of the computational cost of ResNet or VGG.
- **Classifier**: A custom fine-tuned head trained to distinguish between **Ripe**, **Unripe**, and **Overripe** states.

### 2. Fruit Identity (Deep Signature KNN)
Instead of a simple one-size-fits-all classifier, we use **Deep Feature Signatures**:
- The model extracts a high-dimensional feature vector from the image.
- **Cosine Similarity Algorithm**: The system performs a vectorized comparison between the uploaded image's signature and a pre-calculated "bank" of training signatures.
- **1-NN Matching**: The fruit is identified as the closest match in the signature space. This allows the model to handle new fruit types with minimal retraining.

### 3. Ripeness Analysis
Once the fruit is identified, the classifier head predicts the ripeness level. We implement **Logit Calibration** to nudge probabilities in favor of specific categories (like Oranges or Ripe states) where the model might otherwise show bias due to dataset imbalances.

---

## 📸 The Visual Pipeline

The system processes images through a multi-stage industrial vision pipeline:

1.  **Preprocessing**: Grayscale conversion, Gaussian blurring, and **Sobel Edge Detection** to highlight fruit boundaries.
2.  **Object Isolation**: Morphological operations (Closing and Dilation) to bridge gaps in detections and create solid masks.
3.  **Contour Detection**: Finding and filtering continuous shapes based on area and aspect ratio.
4.  **Bounding Boxes**: Auto-cropping individual fruits for independent analysis.
5.  **Ensemble Classification**: Results are averaged across all detected crops to provide a robust final verdict.

---

## ⚡ Performance Features

- **Vectorized Inference**: Uses PyTorch's native tensor operations for identity matching (takes microseconds).
- **Signature Caching**: Fruit identity signatures are serialized to `fruit_sigs.pt` locally.
- **Orientation Invariant**: The deep features extracted are robust to rotation, scaling, and varying ambient light conditions.

---

## 🛠️ Requirements

- `streamlit`
- `torch` & `torchvision`
- `opencv-python`
- `Pillow`
- `numpy`
- `scikit-image`
