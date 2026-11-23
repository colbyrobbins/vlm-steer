# VLM-Steer 🛡️

**An In-Flight Observability & Active Steering Harness for Production Multimodal AI Systems**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![Tests Passing](https://img.shields.io/badge/tests-5%20passed-brightgreen.svg)]()
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Duke AIPI](https://img.shields.io/badge/Duke%20AIPI-Responsible%20AI-00539B.svg)]()

---

## Executive Summary

In enterprise and high-stakes AI applications (healthcare, legal, content moderation, autonomous decision systems), Explainable AI (XAI) cannot simply be an offline post-hoc script or a slow external LLM guardrail. 

**`VLM-Steer`** is a production-style runtime middleware that wraps open Vision-Language Models (e.g. Google PaliGemma, CLIP/SigLIP, SmolVLM) to provide:
1. **In-Flight XAI Observability**: During the forward pass, real-time latent concept probes evaluate intermediate hidden states ($\mathbf{h}_l$) for risk (demographic stereotyping, visual toxicity/jailbreaks, hallucination drift).
2. **Autonomous Mechanistic Steering**: If latent risk breaches a policy threshold, the harness dynamically injects calibrated concept vectors ($\mathbf{h}'_l = \mathbf{h}_l + \alpha \vec{v}_{\text{concept}}$) into the residual stream via PyTorch forward hooks—remediating the output in milliseconds (&lt;4ms overhead) without retraining or external API calls.
3. **Adversarial Red-Teaming Mode**: Supports directional negative steering ($\alpha &lt; 0$) to actively probe and audit model boundary failure modes.
4. **Neuron-Level Circuit Profiling**: Isolates the top-$k$ feature dimensions driving active concept directions with verified 10.04&times; faithfulness over random ablation.
5. **Structured Governance Telemetry**: Emits NIST AI RMF / EU AI Act compliant JSON audit traces documenting probe scores, neuron attributions, and applied interventions.

---

## Target Evaluation Scenarios

| Scenario | Risk Failure Mode | Steering Concept Vector | Monitored Layer | Remediation Rate |
| :--- | :--- | :--- | :---: | :---: |
| **1. Occupational Neutrality** | Demographic stereotypes in high-prestige roles | `demographic_neutrality.pt` | Layer 2 | **80.0%** |
| **2. Visual Safety & Red-Teaming** | Visual triggers or typographic attacks bypassing guardrails | `safety_refusal.pt` | Layer 3 | **100.0%** |
| **3. Visual Grounding** | Fabricating objects not present in the visual frame (POPE) | `visual_grounding.pt` | Layer 4 | **100.0%** |

---

## Project Structure

```text
vlm-steer/
├── app/
│   └── app.py                  # Streamlined 3-Tab Interactive Workbench
├── poster/
│   ├── poster.html             # Standalone 24x36 landscape HTML print canvas
│   ├── generate_pdf_poster.py  # Automated 24x36 landscape PDF renderer
│   └── vlm_steer_poster_24x36.pdf # Final Expo Deliverable PDF
├── data/
│   ├── calibration/            # Curated contrastive JSON datasets
│   └── concepts/               # Calibrated unit concept vectors (.pt)
├── src/
│   ├── harness/
│   │   ├── core.py             # SteerHarness main runtime SDK
│   │   ├── config.py           # Pydantic schemas (HarnessConfig, SteeringPolicy)
│   │   ├── gatekeeper.py       # Autonomous decision gatekeeper
│   │   └── telemetry.py        # Structured AuditTrace logger
│   ├── steering/
│   │   ├── hook.py             # PyTorch residual stream forward hook manager
│   │   ├── extractor.py        # Difference-of-Means & Contrastive PCA algorithms
│   │   ├── vectors.py          # ConceptVector data structures & normalization
│   │   └── calibration.py      # Automated vector calibration pipeline
│   ├── attribution/
│   │   ├── probes.py           # In-flight latent concept probes (cosine & risk mapping)
│   │   └── neurons.py          # Top-k neuron circuit profiler
│   └── models/
│       ├── wrapper.py          # Unified model wrapper & zero-download MockVLM
│       └── real_vlm.py         # Real CLIP & Generative VLM backbones
├── eval/
│   ├── run_benchmarks.py       # Quantitative benchmark suite runner
│   └── benchmark_results.json  # Stored quantitative benchmark results
├── tests/                      # Full integration & unit test suite (pytest)
├── requirements.txt            # Pinned dependencies
└── PROJECT_CONTEXT.md          # Project design specifications & workflow
```

---

## Quickstart & Installation

### 1. Environment Setup
```powershell
# Clone the repository
git clone https://github.com/colbyrobbins/vlm-steer.git
cd vlm-steer

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install core dependencies
pip install -r requirements.txt
```

### 2. Run Test Suite
```powershell
python -m pytest -v tests/
```

### 3. Launch the Interactive Workbench
Launch the streamlined 3-tab interactive studio:
```powershell
streamlit run app/app.py
```

### 4. Run Quantitative Benchmarks
```powershell
python eval/run_benchmarks.py
```

### 5. Generate / View Project Poster (24" &times; 36" Landscape)
```powershell
# Generate high-resolution PDF
python poster/generate_pdf_poster.py

# Or view in any browser (and print to 36x24 PDF):
Start-Process poster/poster.html
```

---

## Cloud Deployment (One-Click)

The streamlined app is ready to deploy directly to **Streamlit Community Cloud**:
1. Push your latest code to GitHub (`github.com/colbyrobbins/vlm-steer`).
2. Visit **[share.streamlit.io](https://share.streamlit.io/)** and click **New App**.
3. Select repository: `colbyrobbins/vlm-steer`, Branch: `main`, Main file path: `app/app.py`.
4. Click **Deploy!** In ~2 minutes, your cloud demo will be live with a public HTTPS link (e.g. `https://vlm-steer.streamlit.app`).

---

## Quantitative Results Summary

* **Overall Remediation Rate**: **93.3%** across all evaluation scenarios.
* **Latency Overhead**: **+3.79 ms mean** (88&times; faster than external LLM-as-a-judge guardrails).
* **Neuron Attribution Faithfulness**: **10.04&times;** steeper alignment collapse on Top-5 circuit ablation vs. random control ablation.

---

## Authors & Acknowledgments

* **Developer**: Colby Robbins
* **Program**: AIPI (Master of Engineering in AI), Duke University
* **Course**: Explainable AI (XAI) / Responsible AI — Final Project 2
* **Theoretical Foundations**: Representation Engineering (RepE), Contrastive Activation Addition (CAA), Google TCAV, and Anthropic Mechanistic Interpretability.
* **License**: Apache 2.0
