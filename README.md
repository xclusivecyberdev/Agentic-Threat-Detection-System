# Agentic Threat Detection System

**Autonomous network threat detection using deep learning and agentic AI**

An autonomous agent that uses a deep learning model (LSTM or Transformer) to analyze network logs, detect anomalies, and autonomously take action (block IP, raise alert, log incident). This directly combines deep learning + agentic behavior + your CTI expertise.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green.svg)](https://langchain.com)
[![Status](https://img.shields.io/badge/Status-In%20Development-orange.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Status: This project is currently under active development as part of a postgraduate research portfolio. Training and evaluation are ongoing. Results will be updated as experiments are completed.**

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Why It Matters](#2-why-it-matters)
3. [Methodology](#3-methodology)
4. [System Architecture](#4-system-architecture)
5. [Model Architecture](#5-model-architecture)
6. [Dataset](#6-dataset)
7. [Installation & Setup](#7-installation--setup)
8. [Usage](#8-usage)
9. [Results](#9-results)
10. [Explainability & Agent Decisions](#10-explainability--agent-decisions)
11. [Limitations & Known Issues](#11-limitations--known-issues)
12. [Future Work](#12-future-work)
13. [Research Context](#13-research-context)
14. [References](#14-references)

---

## 1. Problem Statement

Intrusion Detection Systems (IDS) in most network environments today are primarily rule-based and signature-driven. They work well against known attack patterns but struggle with novel threats, generate high volumes of false positives, and require continuous human oversight to act on detections.

This project explores whether a system combining a deep learning detection model with an autonomous decision-making agent can:

1. Detect network-based threats from raw flow-level features with reasonable accuracy
2. Make context-aware response decisions without requiring a human to act on every alert
3. Produce transparent, human-readable reasoning for each action it takes

The core research question is:

> *To what extent can an agentic AI framework — using a Perceive → Reason → Act loop — complement a deep learning threat classifier to enable more autonomous and explainable network security responses?*

This question is directly relevant to the broader challenge of designing agentic AI systems that are deployable in real-world, high-stakes environments.

---

## 2. Why It Matters

### The operational challenge

Security Operations Centers (SOCs) deal with a volume of alerts that is difficult to handle manually. Analysts spend significant time triaging low-confidence or redundant alerts, which delays response to actual threats. Most existing automated tools either act on rigid rules (which do not adapt) or surface detections without taking any action at all.

### The research gap

There is growing interest in combining deep learning-based threat detection with autonomous agent frameworks — particularly multi-agent and agentic AI architectures — to close the gap between detection and response. However, most research treats these as separate problems. This project attempts to connect them into a single pipeline.

### What this project contributes

- A working implementation of a BiLSTM + CNN ensemble for multi-class network threat classification on the CICIDS 2017 benchmark dataset
- An agentic decision loop built with LangChain that takes the model's output and autonomously selects a response action (block, alert, escalate, or ignore)
- A logging and explainability layer that records the agent's reasoning for every decision in structured, human-readable format
- A Streamlit dashboard for monitoring detections and agent decisions in real time

This is a research prototype, not a production system. It is intended to demonstrate the feasibility of the approach and support further investigation.

---

## 3. Methodology

### 3.1 Overview

The pipeline consists of four stages:

```
Raw network flow data
        ↓
Preprocessing (normalization, feature engineering, windowing)
        ↓
Deep learning model (BiLSTM + CNN → threat score + class)
        ↓
Agentic decision loop (Perceive → Reason → Act → Log)
        ↓
Response action (block IP / raise alert / escalate / ignore)
```

### 3.2 Data and preprocessing

- **Source**: CICIDS 2017 dataset (Canadian Institute for Cybersecurity), which contains labelled network flow records covering benign traffic and 14 attack types
- **Features**: 78 flow-level features including packet length statistics, inter-arrival times, flow duration, and protocol flags
- **Steps**: Remove NaN and infinity values; normalize features using Min-Max scaling; apply SMOTE oversampling to address class imbalance; create sliding windows of 50 timesteps for LSTM input
- **Split**: 70% training, 15% validation, 15% test (stratified)

### 3.3 Model training

- **Loss function**: Focal Loss (Lin et al., 2017) — chosen because it down-weights easy benign examples and focuses learning on harder, less frequent threat classes
- **Optimizer**: AdamW with cosine annealing learning rate schedule
- **Regularization**: Dropout (p=0.3) and L2 weight decay
- **Training**: Up to 50 epochs with early stopping (patience = 7)

### 3.4 Agentic decision framework

The agent is implemented using LangChain's ReAct (Reason + Act) framework. Given a threat detection from the model, the agent:

1. Reads the threat type, confidence score, and source IP
2. Checks a policy layer (hardcoded thresholds and whitelists)
3. Consults a sliding memory window of recent incidents for context
4. Selects and executes one or more response tools
5. Logs its reasoning in structured JSON format

The five available tools are: `block_ip`, `raise_alert`, `isolate_process`, `log_incident`, and `escalate_to_human`.

---

## 4. System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                  DATA INGESTION LAYER                    │
│  Network logs │ System events │ API logs │ Threat feeds  │
└───────────────────────────┬──────────────────────────────┘
                            │
               Preprocessing pipeline
         (normalize, window, feature engineering)
                            │
┌───────────────────────────▼──────────────────────────────┐
│                  DEEP LEARNING CORE                      │
│                                                          │
│   BiLSTM Encoder  +  1D-CNN Classifier                   │
│          └─────────────┬──────────────┘                  │
│                Ensemble fusion head                      │
│                        │                                 │
│            Threat class + confidence score               │
└───────────────────────────┬──────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────┐
│           AGENTIC DECISION LOOP (LangChain ReAct)        │
│                                                          │
│   PERCEIVE → REASON → ACT → REFLECT → (loop)            │
│      │           │        │       │                      │
│   Score in    Policy   Tools   Memory update             │
└───────────────────────────┬──────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────┐
│                 RESPONSE ACTIONS                         │
│   Block IP │ Raise alert │ Isolate process │ Log │ Escalate│
└──────────────────────────────────────────────────────────┘
```

---

## 5. Model Architecture

### BiLSTM Encoder

Takes a sequence of 50 timesteps and captures temporal patterns in network flow behaviour.

```python
class BiLSTMEncoder(nn.Module):
    def __init__(self, input_dim=78, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.layer_norm(out[:, -1, :])  # last timestep
```

### 1D-CNN Classifier

Processes the same feature vector as a spatial pattern, using three convolutional layers with batch normalization and pooling.

### Ensemble fusion

The outputs of the BiLSTM and CNN are concatenated and passed through a fully connected classification head:

```
BiLSTM output (512) + CNN output (128)
        → Linear(640, 512) → ReLU → Dropout
        → Linear(512, 256) → ReLU
        → Linear(256, 15)  → Softmax
```

**Total parameters**: approximately 4.2 million  
**Target classes**: 15 (1 benign + 14 attack types from CICIDS 2017)

---

## 6. Dataset

| Property | Detail |
|----------|--------|
| Name | CICIDS 2017 |
| Source | Canadian Institute for Cybersecurity |
| Records | ~2.8 million labelled network flows |
| Features | 78 per flow |
| Classes | 15 (benign + 14 attack types) |
| Format | CSV |
| License | Public research use |

**Attack types**: Benign, DoS Hulk, DoS GoldenEye, DoS Slowloris, DoS Slowhttptest, Heartbleed, FTP-Patator, SSH-Patator, Web Attack (Brute Force / XSS / SQL Injection), Infiltration, Bot, PortScan, DDoS

**Download**: [https://www.unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html)

---

## 7. Installation & Setup

### Requirements

- Python 3.10+
- GPU recommended but not required (CPU training is slow on this dataset)

### Clone and install

```bash
git clone https://github.com/xclusivecyberdev/agentic-threat-detection.git
cd agentic-threat-detection
pip install -r requirements.txt
```

### Environment variables

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key (used by the LangChain agent)
```

### Download and prepare data

```bash
# See instructions
python scripts/download_data.py

# Once CSVs are in data/raw/:
python scripts/preprocess.py --input data/raw/ --output data/processed/
```

---

## 8. Usage

### Train the model

```bash
python train.py --config configs/train_config.yaml
```

### Evaluate a saved checkpoint

```bash
python evaluate.py --config configs/train_config.yaml \
                   --checkpoint models/checkpoints/best_model.pt
```

### Run the agent (simulation mode)

```bash
python agent/run_agent.py --mode simulate --data data/processed/test.pkl
```

### Launch the monitoring dashboard

```bash
streamlit run dashboard/app.py
```

### Run tests

```bash
make test
```

---

## 9. Results

> **This section will be updated as experiments are completed. The project is currently in active development.**

### Current status

| Component | Status |
|-----------|--------|
| Data preprocessing pipeline | Complete |
| BiLSTM encoder | Complete |
| CNN classifier | Complete |
| Ensemble fusion model | Complete |
| Focal loss + training loop | Complete |
| Agent tools and policy engine | Complete |
| LangChain ReAct agent | Complete |
| Model training on CICIDS 2017 | In progress |
| Formal evaluation (F1, ROC-AUC) | Pending training completion |
| SHAP explainability analysis | Pending |
| Agent simulation benchmarking | Pending |

### Preliminary observations (simulation mode)

During initial testing with randomly initialized weights and simulated threat scores (to validate the agent pipeline before training is complete), the agent loop behaves as expected:

- Threats above the 95% confidence threshold trigger automatic IP blocking
- Threats between 80–95% confidence raise an alert without blocking
- Threats below 60% confidence are escalated for human review
- All decisions are logged with structured reasoning

Quantitative accuracy, F1-score, and ROC-AUC results will be added here once the model training run on CICIDS 2017 is complete.

### Planned evaluation metrics

- Per-class F1 score across all 15 threat categories
- Macro-average F1 and ROC-AUC
- False positive rate (specifically for the benign class)
- Agent action appropriateness (manual review of a sample of agent decisions)
- Mean time from detection to response action

---

## 10. Explainability & Agent Decisions

Every action taken by the agent is written to `results/logs/incidents.jsonl` in the following format:

```json
{
  "timestamp": "2025-08-14T03:42:11Z",
  "threat_type": "DDoS",
  "confidence": 0.97,
  "source_ip": "192.168.1.105",
  "action_taken": "auto_block",
  "reasoning": "Confidence of 97% exceeds the auto-block threshold of 95% for
                 threat type DDoS. No prior false positive history for this
                 subnet. Policy: block for 3600 seconds and raise critical alert.",
  "escalated_to_human": false
}
```

The reasoning field is generated by the LangChain ReAct agent before each tool call. The intent is that a human analyst reviewing the log can understand why each decision was made, which is important for auditability in security environments.

This explainability approach is a deliberate design choice informed by the broader challenge in agentic AI of making autonomous decisions interpretable and trustworthy.

---

## 11. Limitations & Known Issues

**Dataset limitations**
- CICIDS 2017 is a well-known benchmark but it was generated in a controlled lab environment. Real-world traffic distributions differ and the model may not generalise without fine-tuning on live data.
- The dataset is from 2017. Some attack patterns have evolved significantly since then.

**Model limitations**
- The model has not yet been tested against adversarial inputs designed to evade detection.
- Encrypted traffic (TLS/HTTPS) limits available features, so the model relies on metadata and flow statistics rather than payload content.
- Class imbalance remains challenging for rare classes such as Heartbleed and Infiltration, even with SMOTE applied.

**Agent limitations**
- The LangChain ReAct agent uses an LLM for reasoning, which introduces latency and a dependency on an external API. This is not suitable for high-throughput real-time environments in its current form.
- The agent's reasoning can occasionally be inconsistent for borderline confidence scores. Constrained tool schemas help but do not eliminate this entirely.
- The current implementation is single-node and does not scale to distributed log ingestion.

**Development limitations**
- Full training and evaluation results are not yet available.
- The live mode of the agent (`--mode live`) is partially implemented and not yet connected to a real log ingestion pipeline.

---

## 12. Future Work

### Near-term (next 3–6 months)

- Complete model training on CICIDS 2017 and document results
- Implement the live log ingestion pipeline using a file watcher or simple Kafka consumer
- Evaluate the model under basic adversarial perturbation to understand robustness
- Replace LLM-based reasoning with a lighter, faster rule-augmented decision layer for high-throughput scenarios

### Medium-term research directions

- **Federated learning**: Explore whether the detection model can be trained across distributed nodes without centralising raw log data, which would be relevant to privacy-preserving threat intelligence sharing
- **Reinforcement learning agent**: Investigate replacing the ReAct agent with a policy-gradient RL agent trained in a simulated network environment (e.g., CybORG), which would allow the agent to learn response policies rather than follow predefined rules
- **Graph-based detection**: Model network topology and lateral movement as a dynamic graph, which may improve detection of multi-stage attacks that are difficult to catch from individual flow records
- **Multi-agent coordination**: Extend the architecture to multiple specialised agents (network, endpoint, identity) coordinated by a higher-level orchestrator

These directions are informed by current gaps in the literature and are intended as the basis for further research rather than near-term implementation goals.

---

## 13. Research Context

This project is part of a postgraduate research portfolio developed in parallel with an M.Tech in Cybersecurity at the Federal University of Technology, Akure. The M.Tech research focuses on a Cyber Threat Intelligence (CTI) framework for VTU platforms, which shares thematic overlap with this project in terms of threat modelling and autonomous detection.

This implementation was developed to explore the intersection of deep learning, agentic AI, and cybersecurity — specifically to build practical familiarity with agentic frameworks (LangChain, ReAct) and their application to real-world security problems. It is not a published research project but is shared openly to document the work and invite feedback.

The project is relevant to ongoing PhD research interests in agentic AI systems, autonomous task management, and explainable AI in security-critical domains.

---

## 14. References

1. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. *ICISSP 2018*, 108–116.

2. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2022). ReAct: Synergizing reasoning and acting in language models. *arXiv preprint arXiv:2210.03629*.

3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

4. Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. *ICCV 2017*, 2980–2988.

5. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*, 4765–4774.

6. Chase, H., et al. (2022). LangChain [Software]. Available at: https://github.com/langchain-ai/langchain

7. Lowe, D. G., Standen, M., & Schwartz, J. (2021). CybORG: A gym for the development of autonomous cyber agents. *arXiv preprint arXiv:2108.09118*.

---

## Author

**Awodola Olusola Ebenezer**
M.Tech Cybersecurity — Federal University of Technology, Akure
B.Sc. Computer Science — Federal University Oye-Ekiti (CGPA: 3.22)
GitHub: [@xclusivecyberdev](https://github.com/xclusivecyberdev)
Email: oluebenawodola@gmail.com

---

*This project is in active development. Contributions, suggestions, and constructive feedback are welcome.*
