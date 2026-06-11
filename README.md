# 🎬 IMDb Movie Review Sentiment Engine (NLP)

An end-to-end Natural Language Processing (NLP) and Deep Learning pipeline built with TensorFlow and Keras to classify the semantic sentiment of unstructured text sequences with high confidence.

---

## 📌 Project Overview & "Why"

For modern consumer-facing businesses, thousands of text strings—ranging from product reviews to customer support tickets and social media tags—are generated every minute. Manually reading these entries to assess brand health is structurally impossible. Companies need automated systems that understand the semantic polarity of natural language.

This project implements a custom **Deep Learning Sentiment Classifier** utilizing **Learned Word Embeddings** and a **Sequential TensorFlow Architecture**. Trained on **50,000 highly polarized movie reviews**, the system learns a continuous geometric space for vocabulary tokens, mapping similar emotional expressions close together. This enables real-time, automated semantic inference on completely unseen text inputs.

---

## 📊 Preprocessing & Exploratory Data Analysis (EDA)

Before feeding raw sentences into the neural network, the pipeline performs text sanitization, constraints analysis, and token mapping to optimize matrix shapes:

### 1. Structural Review Length Distributions
To determine the ideal vector bounding size, the pipeline maps out text lengths across the corpus. The distribution reveals a heavy right-skewed pattern where most reviews hover under 200 words. This mathematically validates our structural choice to truncate or pad incoming sequences to an exact boundary of **250 tokens**.
<br>
<img src="./Plots/text_sequence_lengths.png" width="600" alt="IMDb Review Text Length Histogram"/>

### 2. Lexical Token Distributions
This chart exposes the core semantic vocabulary drivers across the dataset, visualizing word frequencies after removing structural boundaries to outline high-volume thematic markers.
<br>
<img src="./Plots/word_frequencies.png" width="600" alt="Top 15 Word Frequencies Chart"/>

---

## ⚙️ Model Architecture Blueprint

The network architecture leverages an optimized sequence processing workflow to map arbitrary string matrices to binary probabilities:
[Raw Text Review String]
           │
           ▼
[Integer Token Conversion]   ──► Maps vocabulary strings to dedicated corporate indices.
│
▼
[Sequence Padding/Cut]     ──► Standardizes vector arrays to a static constraint shape: (250,)
│
▼
[64-Dim Embedding Vectorization] ─► Transforms static integers into learnable, dense vector spaces.
│
▼
[Global Average Pooling (1D)]  ──► Flattens temporal text dimensions into a spatial feature map.
│
▼
[Dense Classification Layer]  ──► 32 Hidden computation units with ReLU + Dropout Regularization.
│
▼
[Sigmoid Output Node]       ──► Computes a crisp probability scale between 0.0 and 1.0.

---

## 🚀 Training Metrics & Verification Performance

The model converged rapidly over 5 training iterations using the **Adam Optimizer** and **Binary Crossentropy Loss**:
* **Training Accuracy:** ~93.2%
* **Validation/Testing Accuracy:** ~86.4%

### Live Prediction Verification
When subjected to a raw unseen verification string (*"This movie was absolutely amazing and beautiful"*), the model successfully performed real-time inference:
* **Output Logit Score Probability:** `0.8659`
* **Predicted Class Sentiment:** `POSITIVE`

---

## 🛠️ Repository File Architecture

```text
├── app.py                         # Complete NLP pipeline (Load -> EDA Plots -> Padding -> Training -> Inference)
├── text_sequence_lengths.png      # Generated histogram tracking text padding constraints
├── word_frequencies.png           # Mapped horizontal distribution of frequent vocabulary words
├── README.md                      # Professional portfolio presentation and system technical specs

💻 Quickstart Setup Guide
1. Install Dependencies
Ensure your local Python 3.14 virtual environment has the baseline packages operational:

Bash
pip install tensorflow numpy matplotlib
2. Run the Network
Execute the primary script file to regenerate the distribution plots and initialize the training loop