# Multimodal Fake News Detection

An end-to-end multimodal machine learning pipeline that detects fake news by combining **visual features (ResNet50)** and **textual features (BERT)** from the Fakeddit dataset.

## Pipeline Overview
1. **Data Cleaning:** Loaded `multimodal_train.tsv` (**564,000** records, **16** columns) and removed incomplete entries missing text, image URLs, or labels (**562,466** clean records).
2. **Stratified Sampling & Image Collection:** Selected a **5,000-record** stratified pilot sample preserving class proportions (**60.6% Fake / 39.4% True**). Downloaded images concurrently using `ThreadPoolExecutor`, yielding **4,758** verified image-text pairs.
3. **Feature Extraction:**
   - **Images:** Extracted **2,048-dimensional** embeddings using pre-trained **ResNet50** (ImageNet weights, global average pooling).
   - **Text:** Extracted **768-dimensional** `[CLS]` embeddings using **BERT (`bert-base-uncased`)**.
4. **Feature Fusion:** Concatenated image and text embeddings into a **2,816-dimensional** multimodal feature vector.
5. **Modeling & Evaluation:** Benchmarked **Logistic Regression**, **SVM (RBF kernel)**, and **XGBoost** using a stratified 80/20 train-test split, `StandardScaler`, and class balancing.

## Model Performance

| Model | Accuracy | Precision (True) | Recall (True) | F1-Score (True) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 78.05% | 0.71 | 0.72 | 0.71 | 0.7681 |
| **SVM (RBF)** | **84.66%** | **0.77** | **0.85** | **0.81** | **0.8466** |
| XGBoost | 82.46% | 0.78 | 0.75 | 0.77 | 0.8111 |

*Note: **SVM (RBF)** achieved the best overall performance (**84.66% accuracy**, **0.85 weighted F1**, **0.8466 ROC-AUC**).*

## Tech Stack
- **Languages & Data:** Python, Pandas, NumPy
- **Deep Learning / Feature Extraction:** TensorFlow/Keras (ResNet50), PyTorch & Hugging Face Transformers (`bert-base-uncased`)
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib, Seaborn
