# 🔐 SDN-AI: AI-Powered Software Defined Network Traffic Classifier

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![Ryu SDN](https://img.shields.io/badge/Ryu-4.34-green.svg)](https://ryu-sdn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Accuracy](https://img.shields.io/badge/QoS%20Accuracy-91.7%25-brightgreen.svg)]()

> A real-time, two-layer AI system that sits inside a Ryu SDN controller and simultaneously **detects network attacks** (Layer 1) and **classifies traffic for QoS** (Layer 2) — all at line speed.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Project Structure](#project-structure)
- [Datasets](#datasets)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Model Performance](#model-performance)
- [Training Your Own Models](#training-your-own-models)
- [Contributing](#contributing)

---

## Overview

This project implements an **AI-driven SDN controller** using the **Ryu framework** and **Mininet** network emulator. It uses two stacked machine learning models:

| Layer | Task | Dataset | Model | Accuracy |
|-------|------|---------|-------|----------|
| **Layer 1** | Attack / Intrusion Detection | CICIDS 2017 | Soft Voting Ensemble (RF + ET + XGB + LGB + GBT) | ~99% |
| **Layer 2** | QoS Traffic Classification | ISCX VPN-NonVPN | Soft Voting Ensemble (RF + ET + XGB + LGB) | ~91.7% |

When a flow is detected as **malicious** → it is **blocked** immediately.  
When a flow is **benign** → it is classified into a traffic type (VoIP, Streaming, Browsing, FTP, P2P, Chat) and given the **appropriate QoS priority**.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                   Mininet Topology                       │
│   h1 ──┐                                                 │
│   h2 ──┤── s1 ──── s2 ── h3                              │
│        │                                                 │
│        └─── RemoteController (Ryu, port 6633)            │
└──────────────────────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│               Ryu SDN Controller (ryu_app.py)            │
│                                                          │
│   PacketIn → Timestamp Cache → FlowStats Poll (5s)       │
│                                                          │
│   ┌────────────────────────────────────────────────┐     │
│   │          feature_extractor.py                  │     │
│   │  32-feature vector (IAT, active/idle windows,  │     │
│   │   burst rate, forward/backward timestamps)     │     │
│   └─────────────────────┬──────────────────────────┘     │
│                         ▼                                │
│   ┌────────────────────────────────────────────────┐     │
│   │           decision_engine.py                   │     │
│   │                                                │     │
│   │  Layer 1: hybrid_model.pkl  →  Attack / Normal │     │
│   │        ↓ (if Normal)                           │     │
│   │  Layer 2: iscx_model.pkl   →  VoIP / Video /   │     │
│   │                                Browsing / FTP / │    │
│   │                                P2P / Chat        │    │
│   └────────────────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────┘
```

---

## Features

- ✅ **Real-time** OpenFlow 1.3 traffic monitoring via Ryu
- ✅ **Two-layer AI** — attack detection first, then QoS classification
- ✅ **Genuine IAT computation** — real per-packet timestamps (not approximated)
- ✅ **Bidirectional flow merging** — combines forward + backward flows before classifying
- ✅ **Background noise filtering** — skips ARP, IPv6, multicast, broadcast
- ✅ **32-feature vector** matching the ISCX dataset field definitions exactly
- ✅ **Mininet topology** — 3 hosts, 2 switches, ready to run with `sudo python3`
- ✅ **Model accuracy evaluation script** — `evaluate_accuracy.py`
- ✅ **Traffic simulator** — generates VoIP/streaming/browsing traffic for testing

---

## Project Structure

```
sdn_ai_project/
│
├── ryu/                          # Ryu SDN controller files
│   ├── ryu_app.py                # Main Ryu application (multi-layer classifier)
│   ├── controller.py             # Alternative DPI-enhanced controller
│   ├── feature_extractor.py      # 32-feature extractor (matches ISCX dataset)
│   ├── decision_engine.py        # Two-layer classification engine
│   └── flow_features.py          # Flow feature definitions
│
├── training/                     # Model training scripts
│   ├── train_iscx.py             # QoS model training (ISCX dataset, Layer 2)
│   ├── train_hybrid.py           # Attack model training (CICIDS2017, Layer 1)
│   ├── train_smote.py            # SMOTE-balanced training pipeline
│   ├── train_cicids.py           # CICIDS-only training
│   ├── preprocess_cicids.py      # CICIDS dataset preprocessing
│   ├── preprocess_iscx.py        # ISCX dataset preprocessing
│   ├── check_labels.py           # Label distribution checker
│   └── beat_draper_gil.py        # Research benchmarking script
│
├── utils/                        # Shared utility modules
│   ├── feature_extractor.py      # Flow feature extraction utilities
│   ├── common_features.py        # Shared feature definitions
│   ├── dpi_extractor.py          # DPI (Deep Packet Inspection) utilities
│   └── feature_config.py         # Feature configuration constants
│
├── models/                       # Trained ML model files
│   ├── hybrid_model.pkl          # Layer 1: Attack detector (CICIDS ensemble)
│   ├── hybrid_scaler.pkl         # Scaler for Layer 1
│   ├── iscx_model.pkl            # Layer 2: QoS classifier (ISCX ensemble)
│   ├── iscx_scaler.pkl           # Scaler for Layer 2
│   └── label_encoder.pkl         # Traffic class label encoder
│
├── dataset/                      # Training datasets (not in Git — download separately)
│   ├── CICIDS2017/               # CIC-IDS-2017 CSV files (attack detection)
│   ├── ISCX/                     # ISCX VPN-NonVPN ARFF files (traffic classification)
│   └── sample_dataset.csv        # Tiny sample for quick testing
│
├── templates/                    # Flask web dashboard template
│   └── index.html
│
├── traffic/                      # Traffic generation scripts
│   └── generate_traffic.sh       # Shell script for synthetic traffic
│
├── sdn_topology.py               # Mininet topology (3 hosts, 2 switches)
├── app.py                        # Flask web dashboard entry point
├── evaluate_accuracy.py          # End-to-end model accuracy evaluation
├── traffic_simulator.py          # Synthetic traffic generator
├── browsing_traffic_generator.py # Browser traffic simulation
├── pcap_analyzer.py              # PCAP file analysis tool
├── live_analyzer.py              # Live packet capture analyzer
├── train_model.py                # Simple model training entry point
├── research_benchmarks.py        # Research paper benchmark comparisons
├── accuracy_notes.md             # Confusion matrix analysis notes
├── requirements.txt              # Python dependencies
└── .gitignore
```

---

## Datasets

This project uses **two public datasets** that are **not included** in the repository due to their large size:

### Layer 1 — CICIDS 2017 (Attack Detection)
- **Source:** [https://www.unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html)
- **Download:** `MachineLearningCSV.zip`
- **Place at:** `dataset/CICIDS2017/`
- **Contains:** DoS, DDoS, Port Scan, Brute Force, Heartbleed, Botnet, Web attacks

### Layer 2 — ISCX VPN-NonVPN (Traffic Classification)
- **Source:** [https://www.unb.ca/cic/datasets/vpn.html](https://www.unb.ca/cic/datasets/vpn.html)
- **Download:** `TimeBasedFeatures-Dataset-*.arff` files
- **Place at:** `dataset/ISCX/`
- **Convert to CSV:** Run `python dataset/ISCX/convert_arff_to_csv.py`
- **Contains:** Browsing, VoIP, Streaming, File Transfer (FT), P2P, Chat traffic

---

## Installation

### Prerequisites

- **OS:** Ubuntu 18.04 / 20.04 (required for Mininet + Ryu)
- **Python:** 3.8+
- **Mininet:** for network emulation
- **Ryu SDN framework:** 4.34

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/sdn-ai-classifier.git
cd sdn-ai-classifier
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ryu SDN framework

```bash
pip install ryu==4.34
```

### 5. Install Mininet (Ubuntu only)

```bash
sudo apt-get install mininet
```

### 6. Download datasets

Download the CICIDS 2017 and ISCX datasets (see [Datasets](#datasets) section above) and place them in the correct folders.

---

## How to Run

### Step 1 — Train the models (skip if using pre-trained models)

```bash
# Train Layer 1: Attack detector (CICIDS 2017)
cd training
python train_hybrid.py

# Train Layer 2: QoS traffic classifier (ISCX)
python train_iscx.py
```

### Step 2 — Start the Ryu SDN Controller

```bash
# From the ryu/ folder
ryu-manager ryu_app.py
```

### Step 3 — Start the Mininet Topology (new terminal)

```bash
sudo python3 sdn_topology.py
```

### Step 4 — Evaluate Model Accuracy

```bash
python evaluate_accuracy.py
```

### Step 5 — Generate Test Traffic (optional)

```bash
python traffic_simulator.py
```

### Step 6 — Launch the Web Dashboard (optional)

```bash
python app.py
# Open http://localhost:5000
```

---

## Model Performance

| Model | Dataset | Accuracy |
|-------|---------|----------|
| Soft Voting Ensemble (RF+ET+XGB+LGB+GBT) | CICIDS 2017 | **~99%** |
| Soft Voting Ensemble (RF+ET+XGB+LGB) | ISCX VPN-NonVPN | **~91.7%** |

### QoS Class Confusion (Layer 2 — known confusions)

| True Class | Confused With | Reason | Fix Applied |
|------------|---------------|--------|-------------|
| BROWSING | STREAMING | Regular IAT | `iat_std_ratio` feature |
| BROWSING | FT | Long active windows | `active_window_count` feature |
| FT | P2P | Symmetric traffic | `bwd_fwd_byte_ratio` (planned) |
| STREAMING | P2P | Idle gaps | `idle_window_count` feature |

---

## Training Your Own Models

The training pipeline is fully customizable:

```bash
# With SMOTE balancing (handles class imbalance)
python training/train_smote.py

# With hyperparameter tuning via GridSearchCV
python training/train_iscx.py   # includes GridSearchCV on 30k subset

# Fast ISCX training (no GridSearch)
python training/train_iscx_fast.py
```

---

## Research Benchmarks

This project compares against published research:

```bash
python research_benchmarks.py
```

See `training/beat_draper_gil.py` for details on the research baseline comparisons.

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-improvement`)
3. Commit your changes (`git commit -m 'Add new feature'`)
4. Push to the branch (`git push origin feature/my-improvement`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgements

- **CICIDS 2017 Dataset** — Canadian Institute for Cybersecurity, University of New Brunswick
- **ISCX VPN-NonVPN Dataset** — Canadian Institute for Cybersecurity, University of New Brunswick
- **Ryu SDN Framework** — [https://ryu-sdn.org](https://ryu-sdn.org)
- **Mininet** — [http://mininet.org](http://mininet.org)
