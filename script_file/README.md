# Temporal Linguistic Escalation in Clinical Notes
### Predicting Patient Deterioration from MIMIC-III Narrative Notes



---

## What this project is about

Every day, nurses and doctors write notes about their patients. Those notes often carry early warning signs; words like *hypotension*, *respiratory distress*, or *worsening*;before anything alarming shows up in vital signs or lab values. Most hospital alert systems ignore these notes entirely.

We wanted to know: **can the language written in the 24 hours before a patient deteriorates actually predict that deterioration?** And if yes, does a simple word-counting model already capture that signal, or does a smarter transformer model add real value?



---

## Key findings

| Model | AUROC | AUPRC |
|---|---|---|
| TF-IDF + Logistic Regression | 0.807 | 0.832 |
| ClinicalBERT (standard, truncated to 512 tokens) | 0.805 | 0.835 |
| ClinicalBERT (sliding-window, full coverage) | **0.838** | **0.856** |

- Truncated ClinicalBERT and TF-IDF were statistically **tied** (DeLong p = 0.84) ; not because the signal is purely lexical, but because BERT was silently truncating 42% of the documents.
- Once we fixed that with a sliding-window approach (99.9% mean coverage), BERT pulled ahead significantly (p < 0.0001).
- Clinical language does measurably escalate before deterioration: **hemodynamic terms appear 3.55× more often**, respiratory terms 3.27× more often, and uncertainty terms 1.63× more often in pre-deterioration windows.

---

## Repository structure

```
📁 clinical-deterioration-nlp/
│
├── 01_data_preparation.ipynb          ← Build the dataset from MIMIC-III
├── 02_baseline_tfidf.ipynb            ← TF-IDF + Logistic Regression baseline
├── 03b_clinicalbert_sliding_window.ipynb  ← Sliding-window ClinicalBERT
├── 04_evaluation_and_analysis_final.ipynb ← Model comparison, calibration, escalation analysis
│
└── README.md
```

---

## How the pipeline works

### Notebook 1 ; Data Preparation

This is the most important notebook and the one that took the most care to get right.

We pulled four tables from MIMIC-III (v1.4): clinical notes, ICU transfers, mechanical ventilation events, and vasopressor administrations. For each admission that experienced a deterioration event, we collected all notes written in the **24 hours before** that event as a positive window. For the negative (stable) control, we went back to the **same patient's** notes from more than 48 hours before the event ; this within-patient design controls for things like patient demographics, baseline severity, and individual clinician writing style.

We then cleaned out leakage: phrases like *ICU*, *intubated*, *norepinephrine*, and radiology-template artifacts like *cm carina* and *portable AP* were removed, because they would give the model an unfair shortcut rather than a real warning signal.

The final dataset: **10,124 text windows** from **9,261 admissions**, balanced 50/50, split at the admission level (70% train / 15% val / 15% test) with zero patient overlap across splits.

### Notebook 2 ; TF-IDF Baseline

A straightforward TF-IDF vectorizer (unigrams + bigrams, top 50,000 features, sublinear TF scaling) paired with L2-regularized Logistic Regression. The strongest positive coefficients pointed to real clinical deterioration language ; *hypotension* (2.90), *trauma* (2.09), *hemorrhage* (1.58), *respiratory distress* (1.26) ; which told us the model was picking up genuine signal, not noise.

Test AUROC: **0.807**, well-calibrated, fully interpretable.

### Notebook 3b ; Sliding-Window ClinicalBERT

We fine-tuned `emilyalsentzer/Bio_ClinicalBERT` ; pretrained on MIMIC-III notes itself ; but addressed BERT's 512-token architectural limit. Rather than truncating long notes, each 24-hour window was split into overlapping 512-token chunks (stride = 128, max 8 chunks), each chunk passed through BERT independently, and the `[CLS]` embeddings were mean-pooled into one representation per window.

Training matched the original for fair comparison: AdamW (lr = 2e-5), weight decay 0.01, effective batch size 32, FP16 mixed precision, early stopping on validation AUROC. Trained on Google Colab with a T4 GPU.

Mean token coverage: **99.9%** vs 75.1% under standard truncation.

Test AUROC: **0.838** ; a +0.033 gain that was highly significant (DeLong p < 0.0001).

### Notebook 4 ; Evaluation and Analysis

Brings all three models together for a fair head-to-head comparison:
- ROC and precision-recall curves
- Pairwise DeLong tests for AUROC significance
- Calibration (reliability diagrams) ; the sliding-window BERT was the best-calibrated model; only the truncated BERT would need post-hoc recalibration before clinical use
- Linguistic escalation analysis across five term categories (uncertainty, worsening, monitoring, respiratory, hemodynamic) using Mann–Whitney U tests

---

## Requirements

```bash
# Core dependencies
pip install pandas numpy scikit-learn matplotlib seaborn joblib tqdm

# For ClinicalBERT notebooks (Colab recommended for GPU)
pip install transformers==4.41.2 datasets==2.19.1 torch
```

Python 3.11 · CUDA-capable GPU recommended for Notebooks 3b and 4 · Random seed fixed at 42 throughout.

---

## Data access

This project uses the **MIMIC-III Clinical Database v1.4**, which requires credentialed access through PhysioNet. You cannot run this code without completing the required training and data use agreement.

1. Complete CITI training at [physionet.org](https://physionet.org)
2. Apply for access to [MIMIC-III Clinical Database](https://physionet.org/content/mimiciii/1.4/)
3. Download and point `MIMIC_ROOT` in Notebook 1 to your local copy

> Note: We used MIMIC-III rather than MIMIC-IV because clinical notes were removed from the public MIMIC-IV release from v2.0 onward.

---

## How to run

```bash
# 1. Clone the repo
git clone https://github.com/jayakrishnaaj/Projectworks_2025.git
cd Projectworks_2025/clinical-deterioration-nlp

# 2. Run notebooks in order
jupyter notebook 01_data_preparation.ipynb      # ~20 min, generates train/val/test CSVs
jupyter notebook 02_baseline_tfidf.ipynb        # ~5 min
# Upload CSVs to Google Drive, then run 03b on Colab
jupyter notebook 04_evaluation_and_analysis_final.ipynb
```

---

## Linguistic escalation results

| Category | Stable (per 1k words) | Pre-Deterioration | Ratio | Significance |
|---|---|---|---|---|
| Hemodynamic | 0.206 | 0.734 | 3.55× | *** (p < 0.001) |
| Respiratory | 0.213 | 0.695 | 3.27× | ** (p < 0.01) |
| Uncertainty | 0.540 | 0.879 | 1.63× | *** (p < 0.001) |
| Worsening | 0.432 | 0.523 | 1.21× | ns |
| Monitoring | 0.002 | 0.000 | ; | ns |

Worsening and monitoring terms did not reach significance, likely because nursing-specific phrasing was diluted in the pooled note mix (41% nursing, 59% other note types).

---

## Main takeaway

The transformer did win; but only after we gave it the full document. Input configuration deserves as much attention as model selection. When BERT was silently discarding half the text in 42% of windows, it looked no better than a bag-of-words model. Once we fixed that, the advantage was real and statistically clear.

Lexical features are still competitive. The strongest warning signs (*hypotension*, *hemorrhage*, *respiratory distress*) are single terms that TF-IDF already captures. But if you want both better discrimination and well-calibrated probability scores, the sliding-window transformer is the right choice; and it doesn't need post-hoc recalibration before clinical use.

---

## Citation

<!-- ```bibtex
@inproceedings{faizan2026temporal,
  title     = {Temporal Linguistic Escalation Patterns in Clinical Narratives Prior to Clinical Deterioration: A MIMIC-III Analysis Using TF-IDF and ClinicalBERT},
  author    = {Faizan, Nadeem M. and Jayakrishna, Ajithkumar Jayasree},
  booktitle = {Proceedings of the Twelfth Italian Conference on Computational Linguistics (CLiC-it 2026)},
  year      = {2026},
  address   = {Palermo, Italy}
}
``` -->

---

## License

Code in this repository is released under the [MIT License](LICENSE).  
The MIMIC-III dataset is subject to its own data use agreement ; do not share raw data publicly.
