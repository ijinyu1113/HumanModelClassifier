# RL Strategy Classifier: Behavioral Model Identification

This repository contains a deep learning pipeline designed to distinguish between different Reinforcement Learning (RL) strategies—specifically **2PRL** (2-Parameter) and **4PRL** (4-Parameter) models—based on trial-by-trial behavioral sequences.

The project utilizes **Gated Recurrent Units (GRUs)** and **SHAP-based interpretability** to identify the "behavioral fingerprints" that define specific decision-making algorithms.

---

## 🚀 Project Overview

Identifying the underlying computational model of an agent from its actions and rewards is a core challenge in Computational Cognitive Neuroscience. This pipeline automates this process by:

1.  **Feature Engineering:** Extracting stimulus-specific behavioral markers (Win-Stay, Lose-Shift).
2.  **Feature Selection:** Using SHAP (Shapley Additive Explanations) and RFECV to identify which features act as "shortcuts" for the model.
3.  **Sequential Classification:** Training a GRU to recognize strategies from temporal history rather than static snapshots.



---

## 📂 Data Setup & Requirements

### ⚠️ Important: Large Data Policy
The simulated behavioral datasets (CSV format) are too large to be hosted directly on GitHub. Users must generate the data using the provided simulation scripts and link them via Google Drive.

### 1. Data Generation
Run the simulation scripts (not included in this repo) to generate CSV files for each model type. The files should contain:
* `agentid`: Unique identifier for the subject.
* `block_no`: The experimental block.
* `stimuli`: The specific stimulus shown.
* `actions` & `rewards`: The agent's choice and the resulting outcome.

### 2. Google Drive Integration
Upload the generated files to your Google Drive in the following structure:
```text
My Drive/
└── RL_Project/
    └── data/
        ├── 2PRL_sim_data.csv
        └── 4PRL_sim_data.csv
---

### Dependencies
```bash
pip install tensorflow shap scikit-learn pandas numpy seaborn matplotlib
---


## 🧠 Pipeline

### 1. Feature Engineering

Raw behavioral data is transformed into **Learning Signatures** by grouping history by `['agentid', 'block_no', 'stimuli']`. This captures how an agent's response to each specific stimulus evolves over time—the core logic of reinforcement learning.

### 2. Interpretability with SHAP

Tree-based SHAP values rank feature importance, allowing us to:

- Verify the model learns true RL dynamics (Win-Stay, Lose-Shift)
- Detect if the model exploits simulation artifacts rather than genuine behavioral signatures

### 3. GRU Architecture

Input → Masking → GRU → Dropout → Dense → Output

| Layer | Function |
|-------|----------|
| **Masking** | Handles variable-length sequences by ignoring padded trials |
| **GRU** | Captures temporal dependencies in decision-making |
| **Dropout** | Prevents overfitting |
| **Dense** | Final binary classification (2PRL vs. 4PRL) |

## 📊 Evaluation
Confusion Matrices: Provides a clear visual breakdown of classification accuracy, showing precisely how well the model distinguishes between 2PRL and 4PRL agents and identifying any systematic biases.

## ✍️ Author

**Ijin Yu**  
CS Undergraduate Researcher, UC Berkeley  
