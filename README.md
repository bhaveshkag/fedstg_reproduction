# FedSTG: Making Federated Learning Forget Less — Super Teacher Guidance for the Non-IID World (PyTorch)

[![Framework](https://shields.io)](https://pytorch.org)
[![Conference](https://shields.io)](https://thewebconf.org)

An unofficial PyTorch reproduction of the WWW 2025 paper:  
> **"Making Federated Learning Forget Less: Super Teacher Guidance for the Non-IID World"**

This repository implements **FedSTG** alongside **FedAKD** and six foundational Federated Learning baselines (**FedAvg, FedProx, SCAFFOLD, MOON, FedNTD, FedDistill**) under non-IID Dirichlet partitions across **MNIST**, **CIFAR-10**, and **CIFAR-100**, including feature space **t-SNE visualization** and saved model checkpoints.

---

## 📌 Overview & Key Findings
In Federated Learning (FL), **non-IID client distributions** induce client drift and **catastrophic forgetting**, causing local models to overwrite previously learned global knowledge. **FedSTG** mitigates this using a **Super Teacher** mechanism that distills stable global representations into local client models.

### Highlights from Our Reproduction
- **Highest Accuracy & Lowest Forgetting:** **FedSTG** achieves **97.71%** test accuracy on MNIST (forgetting: `0.0069`) and **56.88%** on extreme non-IID CIFAR-10 (α = 0.1, forgetting: `0.1884`), outperforming FedAvg (`35.37%`) by **+21.51%** while reducing forgetting by **>70%**.
- **Faster Convergence:** **FedSTG** reaches target accuracy in **16 rounds** on MNIST and **18 rounds** on CIFAR-10 (α = 0.1), compared to **100 rounds** for FedAvg.

---

## 📂 Repository Structure
```text
fedstg_reproduction/
├── checkpoints/           # Saved model weights (e.g., mnist_fedstg_final.pth)
├── clients/               # Client-side local training and distillation routines
├── data/                  # Dataset loaders and Dirichlet non-IID partitioning
├── losses/                # Distillation and task-specific loss functions
├── methods/               # Implementations of FedSTG, FedAKD, FedAvg, FedProx, SCAFFOLD, MOON, FedNTD, FedDistill
├── models/                # Backbone neural network architectures
├── results/               # Per-experiment training logs and metrics
├── server/                # Global server aggregation and Super Teacher management
├── total_result/          # Aggregated benchmark tables and summary outputs
├── utils/                 # Forgetting measure, evaluation metrics, and helper utilities
├── config.py              # Centralized hyperparameters (DATASET, METHOD, LR, TEMPERATURE, BETA, etc.)
├── main.py                # Main entry point to run federated training
├── visualize_tsne.py      # t-SNE feature representation visualization script
└── requirements.txt       # Python dependencies
```

---

## ⚙️ Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com
cd fedstg_reproduction

# 2. Create a virtual environment and install dependencies
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 🚀 Usage

1. **Configure Experiment (`config.py`):**  
   Set your target `DATASET`, `METHOD`, Dirichlet \(\alpha\), local training parameters (`LOCAL_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `WEIGHT_DECAY`), and distillation hyperparameters (`TEMPERATURE`, `BETA`) in `config.py`.

2. **Run Federated Training:**
   ```bash
   python main.py
   ```

3. **Visualize Learned Representations (t-SNE):**
   ```bash
   python visualize_tsne.py
   ```

---

## 📊 Experimental Results

### 1. Test Accuracy (%) & Forgetting Measure (\(\downarrow\))
*Format: `Accuracy % (Forgetting Measure)` — Lower forgetting indicates stronger retention of global knowledge.*

| Methods | MNIST | CIFAR-10 (\(\alpha = 0.1\)) | CIFAR-10 (\(\alpha = 0.3\)) | CIFAR-10 (\(\alpha = 0.5\)) | CIFAR-100 (\(\alpha = 0.1\)) | CIFAR-100 (\(\alpha = 0.5\)) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FedAvg** | 77.97 *(0.2191)* | 35.37 *(0.6357)* | 49.68 *(0.4318)* | 55.60 *(0.3308)* | 32.19 *(0.3463)* | — |
| **FedProx** | 65.81 *(0.3413)* | 34.29 *(0.6300)* | 41.77 *(0.4743)* | 44.40 *(0.4135)* | 29.48 *(0.2000)* | — |
| **SCAFFOLD** | 79.98 *(0.1994)* | 36.03 *(0.6295)* | 50.17 *(0.4261)* | 55.33 *(0.3324)* | 32.35 *(0.3507)* | — |
| **MOON** | 79.45 *(0.2050)* | 34.83 *(0.6421)* | 49.48 *(0.4278)* | 55.72 *(0.3270)* | 32.45 *(0.3563)* | — |
| **FedNTD** | 89.46 *(0.0976)* | 47.11 *(0.4624)* | 54.85 *(0.3026)* | 57.04 *(0.2456)* | 35.33 *(0.1533)* | — |
| **FedDistill** | 90.35 *(0.0903)* | 47.78 *(0.4611)* | 56.72 *(0.2656)* | 58.88 *(0.2008)* | **36.57** *(0.1493)* | — |
| **FedAKD (Ours)** | 81.36 *(1.7896)* | 12.82 *(0.2368)* | 48.39 *(0.1092)* | 62.57 *(0.0712)* | 17.42 *(0.2100)* | **37.36** *(0.2477)* |
| **FedSTG (Ours)** | **97.71** *(**0.0069**)* | **56.88** *(**0.1884**)* | **60.98** *(0.1153)* | **66.70** *(**0.0607**)* | 30.65 *(**0.1266**)* | — |

---

### 2. Communication Rounds to Target Accuracy (\(\downarrow\))
*Number of communication rounds required to reach the target accuracy (`N/A` indicates target was not reached within 100 rounds).*

| Methods | MNIST | CIFAR-10 (\(\alpha = 0.1\)) | CIFAR-10 (\(\alpha = 0.3\)) | CIFAR-10 (\(\alpha = 0.5\)) | CIFAR-100 (\(\alpha = 0.1\)) | CIFAR-100 (\(\alpha = 0.5\)) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FedAvg** | 100 | 100 | 100 | 100 | 100 | — |
| **FedProx** | N/A | 91 | N/A | N/A | N/A | — |
| **SCAFFOLD** | 41 | 94 | 59 | 62 | 90 | — |
| **MOON** | 41 | N/A | 59 | 73 | 87 | — |
| **FedNTD** | 19 | 34 | 33 | 48 | 60 | — |
| **FedDistill** | 16 | 18 | 25 | 43 | 49 | — |
| **FedAKD (Ours)** | **16** | **18** | **25** | **43** | **49** | 100 |
| **FedSTG (Ours)** | **16** | **18** | **25** | **43** | **49** | — |


---

## 🎨 Feature Space Visualization (t-SNE)

t-SNE projection of learned client representations on MNIST showing tighter intra-class clustering and reduced feature drift under **FedSTG**:

<p align="center">
  <img src="results/tsne/fedstg_mnist_tsne.png" width="75%" alt="FedSTG MNIST t-SNE Visualization">
</p>


---

## 📖 Citation
If you use this codebase in your research, please cite the original paper:

```bibtex
@inproceedings{fedstg2025,
  title     = {Making Federated Learning Forget Less: Super Teacher Guidance for the Non-IID World},
  booktitle = {Proceedings of the ACM Web Conference (WWW)},
  year      = {2025}
}
```

---

## 👤 Author
**Bhavesh Kag**  
- GitHub: [@bhaveshkag](https://github.com/bhaveshkag)
- LinkedIn: [Bhavesh Kag](https://www.linkedin.com/in/bhavesh-kag-66b07425b/)
