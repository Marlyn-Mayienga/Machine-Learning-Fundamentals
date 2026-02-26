# Machine Learning Fundamentals

This repository contains a comprehensive machine learning assignment covering three core areas: modular neural networks, parameter-efficient fine-tuning (LoRA), and data engineering.

## Tasks Overview

### [Task 1] The Fundamentals (Math & Optimization)
- **Modular Framework**: Built a neural network from scratch using only **NumPy**.
- **Optimization**: Implemented Stochastic Gradient Descent with **Momentum** and **Mini-batching**.
- **Details**: Derivation of backpropagation gradients for Linear layers and ReLU activations.

### [Task 2] Research Implementation (LoRA)
- **Technique**: Low-Rank Adaptation (LoRA) as described in Hu et al.
- **Implementation**: Wrapped standard PyTorch `nn.Linear` layers with trainable $A$ and $B$ low-rank matrices.
- **Efficiency**: Demonstrated a **~65x reduction** in trainable parameters while maintaining zero inference latency through weight merging.

### [Task 3] Data Engineering (Cleaning & Deduplication)
- **Pipeline**: Automated ingestion and cleaning of the SMS Spam Collection dataset.
- **Deduplication**: Implemented **Fuzzy Deduplication** using TF-IDF and Cosine Similarity to identify semantic duplicates (catching 543 near-duplicates).
- **Privacy**: Automated phone number obfuscation using robust regex patterns.

## Requirements & Setup
- Python 3.x
- NumPy, PyTorch, Pandas, Scikit-learn, Matplotlib, Requests

To run the notebook:
```bash
pip install numpy torch pandas scikit-learn matplotlib requests
jupyter notebook ML_Assignment.ipynb
```

## Results
The notebook includes detailed visualizations and summary statistics for each task, demonstrating convergence in Task 1, efficiency gains in Task 2, and data quality improvements in Task 3.
