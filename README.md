# MedAI

Multimodal clinical decision support: MedAI ranks likely conditions from whatever inputs a patient has (symptoms, risk factors, labs, ECG, chest X-ray, clinical notes), explains each prediction and reports how confident it is.

> **Personal project for learning and demonstration. Not for diagnosing or treating real patients.**

## How it works

No public dataset has every input for the same patients. So MedAI has:

1. **Expert models**: one per input, each trained on the best public data for that input.
2. **Fusion**: an attention model that combines experts. It is trained only on MIMIC, where the same patients have several inputs.
3. **Decision layer**: Top-K ranking, uncertainty, explanations, safety checks and LLM reports.
4. **App**: a FastAPI backend and a dashboard.

For each patient, MedAI uses only the experts that have input.

## Project layout

```
configs/            label maps and dataset settings
data/               datasets (never committed, see data/README.md)
docs/               local planning notes (not committed)
medai/common/       patient-level splits, metrics, calibration
medai/experts/      one package per input: symptoms, risk, labs, ecg, cxr, text
medai/fusion/       multimodal fusion (V4)
medai/api/          FastAPI service (V5)
scripts/            dataset download helpers
tests/              unit tests
```

## Datasets

| Dataset | Input | Access |
| --- | --- | --- |
| [DDXPlus](https://github.com/mila-iqia/ddxplus) | Symptoms, history (synthetic) | Open, CC-BY |
| [BRFSS](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | Risk factors (US survey) | Open |
| [PTB-XL](https://physionet.org/content/ptb-xl/) | ECG | Open |
| [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/) | ECG | Open |
| [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) | Chest X-ray | Open, attribution required |
| [CheXpert](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) | Chest X-ray, reports | Registration |
| [PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) | Chest X-ray, Spanish reports | Request |
| [VinDr-CXR](https://physionet.org/content/vindr-cxr/), [BRAX](https://physionet.org/content/brax/) | Chest X-ray (external tests) | PhysioNet credentialed |
| [MIMIC-IV](https://physionet.org/content/mimiciv/), MIMIC-CXR-JPG, MIMIC-IV-Note, [Symile-MIMIC](https://physionet.org/content/symile-mimic/) | Linked labs, X-ray, ECG, notes | PhysioNet credentialed |

**Data rules:** never commit data or share credentialed files. Never send MIMIC data to online LLM services; use local models. See [PhysioNet's LLM policy](https://physionet.org/news/post/llm-responsible-use/).

## Roadmap

| Version | Goal | Status |
| --- | --- | --- |
| V1 | Symptom and risk-factor experts | In progress |
| V2 | Chest X-ray experts, tested on outside data | Planned |
| V3 | ECG and clinical-text experts | Planned |
| V4 | Fusion on linked MIMIC patients | Planned |
| V5 | API and dashboard | Planned |
| V6 | Ranking, uncertainty, explanations, temporal risk, personalization, knowledge graph, LLM reports, active learning, safety layer | Planned |

## Quick start

```bash
conda create -n medai python=3.11 -y
conda activate medai
pip install -r requirements.txt

python scripts/download_open_data.py --all     # or --help
python -m medai.experts.risk.train_brfss --data data/brfss/LLCP2023.XPT
python -m medai.experts.symptoms.train_ddxplus --data-dir data/ddxplus
pytest
```

## Evaluation rules

- Splits are always patient-level: no patient appears in both training and test.
- Every model reports AUROC, AUPRC, expected calibration error and Brier score, with bootstrap confidence intervals.
- Each expert is calibrated before its scores are used anywhere else.
