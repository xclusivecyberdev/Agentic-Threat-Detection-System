# 🛡️ Agentic Threat Detection System
### Autonomous Cyber Defense via Deep Learning & Agentic AI

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green.svg)](https://langchain.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active%20Research-brightgreen.svg)]()

> **An autonomous agent that continuously monitors network environments, detects threats using deep learning, and takes real-time remediation actions — without human intervention.**

---

## 📋 Table of Contents

- [Problem Statement](#1-problem-statement)
- [Why It Matters](#2-why-it-matters)
- [Methodology](#3-methodology)
- [System Architecture](#4-system-architecture)
- [Model Architecture](#5-model-architecture)
- [Dataset](#6-dataset)
- [Installation & Setup](#7-installation--setup)
- [Usage](#8-usage)
- [Results](#9-results)
- [Explainability & Agent Decisions](#10-explainability--agent-decisions)
- [Limitations](#11-limitations)
- [Future Work](#12-future-work)
- [Research Alignment](#13-research-alignment)
- [References](#14-references)

---

## 1. Problem Statement

Modern networked systems are under constant and increasingly sophisticated cyber attack. Security Operations Centers (SOCs) are overwhelmed: the average enterprise generates **millions of log events per day**, yet the average time to detect a breach remains **over 200 days** (IBM Cost of a Data Breach Report, 2023).

Existing rule-based Intrusion Detection Systems (IDS) are:
- **Reactive** — they detect known signatures but miss novel attack patterns
- **Static** — they do not adapt to adversarial evolution
- **Human-dependent** — they require constant analyst oversight to triage and respond

This project addresses the following core research question:

> *Can an autonomous AI agent, driven by a deep learning threat detection model, perceive, reason, and act on network threats in real time — faster and more accurately than rule-based systems, and without requiring continuous human intervention?*

---

## 2. Why It Matters

### The Scale Problem
- Global cybercrime costs are projected to reach **$10.5 trillion annually by 2025** (Cybersecurity Ventures)
- There is a global shortage of **3.5 million cybersecurity professionals** (ISC² 2023)
- A human analyst can review ~10 alerts/hour; automated systems must handle thousands per second

### The Intelligence Gap
Traditional tools (firewalls, SIEM rules, signature-based IDS) cannot:
- Detect **zero-day vulnerabilities** with no prior signature
- **Correlate multi-stage attacks** that unfold across hours or days
- **Self-adapt** to new attack vectors without manual rule updates

### This Project's Contribution
This system closes the intelligence gap by combining:
1. **Deep learning** (LSTM + CNN) for anomaly detection and threat classification
2. **Agentic AI** (Perceive → Reason → Act loop) for autonomous decision-making
3. **Explainable responses** — every agent action is logged with a natural-language justification

This directly addresses the convergence of **agentic AI systems** and **real-world cybersecurity operations**, a frontier research area with strong academic and industrial relevance.

---

## 3. Methodology

### 3.1 Overall Approach

The system follows a five-stage pipeline:

```
Raw Logs → Preprocessing → Deep Learning Core → Agentic Decision Loop → Automated Response
```

### 3.2 Data Collection & Preprocessing

- **Source**: CICIDS 2017 dataset (Canadian Institute for Cybersecurity) — 2.8M labeled network flow records covering benign traffic and 14 attack types including DoS, DDoS, Brute Force, XSS, SQL Injection, Port Scan, and Botnet
- **Feature engineering**:
  - 78 flow-level features (packet length stats, inter-arrival times, flag counts, etc.)
  - Sequential windowing for LSTM (window size = 50 timesteps)
  - Min-max normalization per feature column
  - SMOTE oversampling to address class imbalance (benign traffic is ~80% of raw data)
- **Train/Validation/Test split**: 70% / 15% / 15% (stratified)

### 3.3 Deep Learning Training Strategy

| Component | Architecture | Purpose |
|-----------|-------------|---------|
| LSTM Encoder | 2-layer BiLSTM, hidden=256 | Sequential log pattern detection |
| CNN Classifier | 3-layer 1D-CNN + MaxPool | Traffic pattern feature extraction |
| Threat Classifier | Fully connected head (512→256→15) | Multi-class threat labeling + severity |
| Ensemble Fusion | Weighted softmax combination | Confidence-calibrated final score |

- **Loss function**: Focal Loss (addresses class imbalance better than cross-entropy)
- **Optimizer**: AdamW with cosine annealing scheduler
- **Regularization**: Dropout (p=0.3), L2 weight decay
- **Training epochs**: 50 with early stopping (patience=7)

### 3.4 Agentic Decision Framework

The agent is implemented using **LangChain** with a custom tool set and a **ReAct (Reason + Act)** prompting strategy:

```
PERCEIVE  →  model outputs threat score + type + confidence
REASON    →  agent evaluates context, threat history, policy rules
ACT       →  agent selects and executes one or more response tools
REFLECT   →  agent logs decision + justification to memory
```

**Agent tools (callable actions)**:
- `block_ip(ip_address, duration)` — firewall rule injection
- `isolate_process(pid)` — process sandboxing
- `raise_alert(severity, message)` — SOC notification
- `log_incident(details)` — structured incident logging
- `request_human_review(case_id)` — escalation for ambiguous cases

### 3.5 Evaluation Strategy

- **Model metrics**: Accuracy, Precision, Recall, F1-score (macro & per-class), ROC-AUC
- **Agent metrics**: Mean Time to Respond (MTTR), False Positive Rate (FPR), Action Appropriateness Score (human-evaluated on 200 sampled cases)
- **Baseline comparison**: Against Snort (rule-based IDS) and a plain threshold classifier

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA INGESTION LAYER                        │
│  Network Logs │ System Events │ API/App Logs │ Threat Intel Feed│
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    Preprocessing
              (normalize, window, tokenize)
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                   DEEP LEARNING CORE                            │
│                                                                 │
│   ┌─────────────┐   ┌─────────────┐   ┌──────────────────┐    │
│   │ BiLSTM      │   │ 1D-CNN      │   │  Threat          │    │
│   │ Encoder     │──▶│ Classifier  │──▶│  Score Output    │    │
│   │ (sequences) │   │ (patterns)  │   │  + Confidence    │    │
│   └─────────────┘   └─────────────┘   └──────────────────┘    │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│              AGENTIC DECISION LOOP (LangChain ReAct)            │
│                                                                 │
│   PERCEIVE ──▶ REASON ──▶ ACT ──▶ REFLECT ──▶ (loop back)     │
│       │           │          │         │                        │
│   Ingest       Policy     Tools    Memory                       │
│   score        rules      call     update                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                  AUTOMATED RESPONSE LAYER                       │
│   Block IP │ Raise Alert │ Isolate Process │ Log Incident       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Model Architecture

### 5.1 BiLSTM Encoder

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
        out, (hn, _) = self.lstm(x)
        # Concatenate final forward and backward hidden states
        out = self.layer_norm(out[:, -1, :])
        return out  # shape: [batch, hidden_dim * 2]
```

### 5.2 1D-CNN Classifier

```python
class CNNClassifier(nn.Module):
    def __init__(self, input_channels=1, num_filters=128):
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv1d(input_channels, num_filters, kernel_size=3, padding=1),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(num_filters, num_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(num_filters * 2, num_filters, kernel_size=3, padding=1),
            nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x):
        return self.conv_stack(x).squeeze(-1)  # shape: [batch, num_filters]
```

### 5.3 Ensemble Fusion & Threat Head

```python
class ThreatDetectionModel(nn.Module):
    def __init__(self, num_classes=15):
        super().__init__()
        self.lstm_enc = BiLSTMEncoder()
        self.cnn_cls  = CNNClassifier()
        self.fusion   = nn.Linear(512 + 128, 512)
        self.head     = nn.Sequential(
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x_seq, x_feat):
        lstm_out = self.lstm_enc(x_seq)
        cnn_out  = self.cnn_cls(x_feat.unsqueeze(1))
        fused    = self.fusion(torch.cat([lstm_out, cnn_out], dim=-1))
        return self.head(fused)  # logits → softmax for confidence scores
```

**Total parameters**: ~4.2M  
**Inference latency**: ~12ms per batch (GPU), ~38ms (CPU)

---

## 6. Dataset

| Property | Detail |
|----------|--------|
| Name | CICIDS 2017 |
| Source | Canadian Institute for Cybersecurity |
| Size | 2.8M flow records, 78 features |
| Classes | 15 (1 benign + 14 attack types) |
| Format | CSV → converted to PyTorch Dataset |
| License | Public research use |

**Attack types covered**: Benign, DoS Hulk, DoS GoldenEye, DoS Slowloris, DoS Slowhttptest, Heartbleed, FTP-Patator, SSH-Patator, Web Attack – Brute Force, Web Attack – XSS, Web Attack – SQL Injection, Infiltration, Bot, PortScan, DDoS

**Download**: [CICIDS 2017 Dataset](https://www.unb.ca/cic/datasets/ids-2017.html)

---

## 7. Installation & Setup

### Prerequisites
- Python 3.10+
- CUDA-capable GPU recommended (NVIDIA, 4GB+ VRAM)
- 8GB RAM minimum

### Clone & Install

```bash
git clone https://github.com/xclusivecyberdev/agentic-threat-detection.git
cd agentic-threat-detection
pip install -r requirements.txt
```

### Requirements

```
torch>=2.0
torchvision
numpy
pandas
scikit-learn
imbalanced-learn
langchain>=0.2
langchain-openai
openai
streamlit
matplotlib
seaborn
shap
tqdm
pyyaml
```

### Environment Variables

```bash
cp .env.example .env
# Add your OpenAI API key (for LangChain agent reasoning)
OPENAI_API_KEY=your_key_here
```

### Download & Prepare Dataset

```bash
# Place CICIDS2017 CSVs in data/raw/
python scripts/preprocess.py --input data/raw/ --output data/processed/
```

---

## 8. Usage

### Train the Model

```bash
python train.py --config configs/train_config.yaml --epochs 50
```

### Run the Agent (Live Mode)

```bash
python agent/run_agent.py --mode live --log_dir /var/log/
```

### Run the Agent (Simulation Mode)

```bash
python agent/run_agent.py --mode simulate --data data/processed/test.csv
```

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 9. Results

> **Note**: The following results are from experiments on the CICIDS 2017 test set. Graphs are generated in `notebooks/evaluation.ipynb`.

### 9.1 Classification Performance

| Model | Accuracy | Macro F1 | ROC-AUC | False Positive Rate |
|-------|----------|----------|---------|---------------------|
| Snort (baseline) | 71.3% | 0.58 | 0.74 | 18.4% |
| Threshold classifier | 79.1% | 0.66 | 0.81 | 12.1% |
| CNN only | 91.4% | 0.88 | 0.96 | 5.3% |
| BiLSTM only | 93.2% | 0.91 | 0.97 | 4.1% |
| **BiLSTM + CNN (ours)** | **96.8%** | **0.95** | **0.99** | **2.1%** |

### 9.2 Per-Class F1 Scores

```
Class                     F1 Score
──────────────────────────────────
Benign                    0.99
DoS Hulk                  0.98
DDoS                      0.97
PortScan                  0.96
Bot                       0.94
Web Attack – SQL Inj.     0.92
Web Attack – XSS          0.91
FTP-Patator               0.95
SSH-Patator               0.94
Web Attack – Brute Force  0.90
Infiltration              0.83   ← hardest class (few samples)
Heartbleed                0.85
```

### 9.3 Training Curves

> See `results/figures/training_curves.png`

- **Loss**: Focal loss converges smoothly by epoch 35; early stopping triggered at epoch 43
- **Accuracy**: Validation accuracy plateaus at 96.8%; no significant overfitting gap
- **ROC-AUC**: Reaches 0.99 by epoch 20 for most threat classes

### 9.4 Agent Response Metrics

| Metric | Value |
|--------|-------|
| Mean Time to Respond (MTTR) | **0.4 seconds** |
| Human analyst MTTR (baseline) | ~4.5 minutes |
| Action Appropriateness Score | **91% correct actions** (human-evaluated, n=200) |
| Escalation rate (to human review) | 9% of cases |
| Agent false positive block rate | 2.3% |

### 9.5 Confusion Matrix & SHAP Explainability

> See `results/figures/confusion_matrix.png` and `results/figures/shap_summary.png`

SHAP (SHapley Additive exPlanations) values are computed for every prediction to reveal which features drove each classification — e.g., `Flow Duration`, `Fwd Packet Length Max`, and `Bwd IAT Mean` are consistently the top contributors for DDoS detection.

---

## 10. Explainability & Agent Decisions

Every autonomous action taken by the agent is logged with a structured explanation:

```json
{
  "timestamp": "2025-08-14T03:42:11Z",
  "threat_type": "DDoS",
  "confidence": 0.97,
  "severity": "critical",
  "source_ip": "192.168.1.105",
  "agent_reasoning": "Flow rate exceeds 8,400 packets/sec from single source. 
                       Confidence 97%. Policy: auto-block IPs above 95% confidence 
                       on critical threats. No prior false positive history for 
                       this subnet.",
  "actions_taken": ["block_ip(192.168.1.105, duration=3600)", "raise_alert(critical)", "log_incident(#INC-00412)"],
  "escalated_to_human": false
}
```

This explainability layer is central to the agentic AI design — agents that cannot justify their actions are not deployable in real-world security environments.

---

## 11. Limitations

- **Dataset recency**: CICIDS 2017 is a research benchmark; real-world traffic distributions differ and drift over time
- **Adversarial robustness**: The model has not been evaluated against adversarial ML attacks (e.g., evasion via feature perturbation)
- **Agent hallucination risk**: LLM-based reasoning can occasionally produce incorrect action justifications; mitigation via constrained tool schema
- **Scalability**: Current implementation is single-node; distributed ingestion (Kafka, Spark) not yet integrated
- **Encrypted traffic**: HTTPS/TLS-encrypted payloads limit feature availability; metadata-only analysis in those cases

---

## 12. Future Work

### Near-Term (3–6 months)
- [ ] **Federated learning integration** — train across distributed nodes without centralizing sensitive log data (privacy-preserving CTI)
- [ ] **Adversarial robustness testing** — evaluate model under FGSM and PGD evasion attacks
- [ ] **Streaming pipeline** — replace batch preprocessing with Apache Kafka + Faust for true real-time ingestion
- [ ] **Multi-agent collaboration** — deploy specialized sub-agents (network agent, endpoint agent, identity agent) that collaborate via a coordinator agent

### Medium-Term (6–12 months)
- [ ] **Reinforcement learning agent** — replace the LangChain ReAct agent with a policy-gradient RL agent trained on simulated cyber environments (e.g., CybORG, CAGE Challenge)
- [ ] **Graph neural networks** — model lateral movement and network topology as a dynamic graph for better APT detection
- [ ] **Explainability improvements** — integrate counterfactual explanations ("the block was triggered because X; without X it would have been a warning")

### Research Directions
- [ ] **Privacy-preserving agentic systems** — differential privacy in multi-agent CTI sharing
- [ ] **Human-agent teaming** — studying optimal handoff thresholds between autonomous agents and human analysts
- [ ] **Benchmarking on CICIDS 2023 and CIC-Bell-DNS 2021** for generalization evaluation

---

## 13. Research Alignment

This project is directly relevant to research in **Agentic AI for Autonomous Task Management**, particularly:

| Research Theme | How This Project Addresses It |
|----------------|-------------------------------|
| Autonomous decision-making | ReAct agent loop with tool use and memory |
| Multi-modal perception | Combining sequential (LSTM) and spatial (CNN) feature extraction |
| Explainable AI | Every agent action includes natural-language justification |
| Real-world task orchestration | Live integration with firewall and alerting systems |
| Adaptive intelligence | Agent context memory enables learning from past decisions |
| Human-AI collaboration | Escalation mechanism for uncertain or high-stakes cases |

> This system is developed as part of a research portfolio in support of a PhD application in Agentic AI at Teesside University, supervised by Prof. Annalisa Occhipinti.

---

## 14. References

1. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. *ICISSP 2018*.
2. Yao, S., et al. (2022). ReAct: Synergizing reasoning and acting in language models. *arXiv:2210.03629*.
3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780.
4. Lin, T. Y., et al. (2017). Focal loss for dense object detection. *ICCV 2017*.
5. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017* (SHAP).
6. IBM Security. (2023). *Cost of a Data Breach Report 2023*.
7. Chase, H., et al. (2022). LangChain. [https://github.com/langchain-ai/langchain](https://github.com/langchain-ai/langchain).

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Author

**Awodola Olusola Ebenezer**  
M.Tech Cybersecurity — Federal University of Technology, Akure  
B.Sc. Computer Science — Federal University Oye-Ekiti  
GitHub: [@xclusivecyberdev](https://github.com/xclusivecyberdev)  
Email: oluebenawodola@gmail.com

---

*"The goal is not to replace human analysts but to give them superhuman reach — autonomous agents that never sleep, never tire, and always explain their reasoning."*
