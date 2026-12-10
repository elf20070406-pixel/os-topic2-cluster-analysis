# Operating Systems Final Project — Topic 2: CPU and Memory Resource Analysis

## Project Overview
This repository contains the reproducible data analysis scripts and generated figures for our Operating Systems final project investigating **CPU and Memory Resource Utilization and Imbalance** using real-world cluster traces from **Alibaba Cluster Trace 2017**.

## Page
https://elf20070406-pixel.github.io/os-topic2-cluster-analysis/

## Dataset Provenance & Scope
- **Official Source:** [Alibaba Cluster Trace Repository](https://github.com/alibaba/clusterdata)
- **Analyzed File:** `server_usage.csv` (Alibaba Cluster Trace 2017)
- **Sampled Subset:** First `50,000` records (covering timestamps from `39,600` to `53,700` seconds across `1,306` unique machines after cleaning).
- **Note:** Raw CSV files are excluded from this repository in accordance with dataset redistribution guidelines. Please download the trace files directly from the official repository.

## Repository Structure
- `analyze_cluster.py`: Main Python script for data cleaning, statistical summaries, utilization classification, state transition analysis, and figure generation.
- `requirements.txt`: Python dependencies required to reproduce the analysis.
- `*.png`: Generated figures included in the technical report.

## How to Reproduce
1. **Clone this repository:**
   ```bash
   git clone <YOUR_GITHUB_REPO_URL>
   cd os-topic2-cluster-analysis
