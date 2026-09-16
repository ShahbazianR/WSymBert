# WSymBERT

**Code and data repository for _“WSymBERT: A Weighted Neuro-Symbolic Model for Interpretable CVSS Prediction”_**

WSymBERT is a neuro-symbolic framework for predicting the eight CVSS Base metrics from natural-language vulnerability descriptions. The framework uses **eight independently trained metric-specific models**—one for each of:

- Attack Vector (**AV**)
- Attack Complexity (**AC**)
- Privileges Required (**PR**)
- User Interaction (**UI**)
- Scope (**S**)
- Confidentiality (**C**)
- Integrity (**I**)
- Availability (**A**)

The repository contains the metric-specific WSymBERT training scripts, the dataset snapshots used by the code, Captum-based attribution/evaluation scripts, and baseline implementations for CVSS-BERT, SecureBERT, and CVEDrill.

> **Research repository status.** This repository accompanies an academic manuscript and is intended for research and reproducibility work. Before archival or public release, verify the dataset files, local model paths, and experiment-specific settings described in the notes below.

---

## Repository structure

```text
Wsymbert_Code_Data/
├── Nvd/
│   ├── Dataset/
│   │   └── final.csv
│   ├── AV.py
│   ├── AC.py
│   ├── PR.py
│   ├── UI.py
│   ├── S.py
│   ├── C.py
│   ├── I.py
│   └── A.py
│
├── combine/
│   ├── Dataset/
│   │   └── final.csv
│   ├── AV.py
│   ├── AC.py
│   ├── PR.py
│   ├── UI.py
│   ├── S.py
│   ├── C.py
│   ├── I.py
│   └── A.py
│
├── CODE_CAPTUM_W/
│   ├── AV_Metric_NVD_GPU0.py
│   ├── AC_Metric_NVD_GPU1.py
│   ├── PR_Metric_NVD_GPU2.py
│   ├── UI_Metric_NVD_GPU3.py
│   ├── S_Metric_NVD_GPU4.py
│   ├── C_Metric_NVD_GPU5.py
│   ├── I_Metric_NVD_GPU6.py
│   ├── A_Metric_NVD_GPU7.py
│   ├── AV_Metric_combine_GPU0.py
│   ├── AC_Metric_combine_GPU1.py
│   ├── PR_Metric_combine_GPU2.py
│   ├── UI_Metric_combine_GPU3.py
│   ├── S_Metric_combine_GPU4.py
│   ├── C_Metric_combine_GPU5.py
│   ├── I_Metric_combine_GPU6.py
│   └── A_Metric_combine_GPU7.py
│
└── wsymbert_baseline/
    ├── av.ipynb
    ├── ac.ipynb
    ├── pr.ipynb
    ├── ui.ipynb
    ├── s.ipynb
    ├── c.ipynb
    ├── i.ipynb
    ├── a.ipynb
    └── cvss_server_autorun.py
```

---

## Method overview

The repository follows a **metric-specific** design rather than a shared multi-head architecture.

For each CVSS metric, the corresponding WSymBERT script performs the following high-level workflow:

```text
Vulnerability description
        ↓
Metric-specific SBERT representation
        ↓
KeyBERT keyword extraction
        ↓
Expert / symbolic keyword weighting
        ↓
Learned token weighting and weighted pooling
        ↓
Metric-specific classifier
        ↓
Predicted CVSS Base-metric label
```

The eight predicted Base-metric labels can subsequently be supplied to the standard CVSS calculator to obtain the numerical Base Score.

---

## CVSS metric labels

The dataset columns follow the compact CVSS notation below.

| Metric | Meaning | Label codes present in the dataset schema |
|---|---|---|
| AV | Attack Vector | `N`, `A`, `L`, `P` |
| AC | Attack Complexity | `L`, `H` |
| PR | Privileges Required | `N`, `L`, `H` |
| UI | User Interaction | `N`, `R` |
| S | Scope | `U`, `C` |
| C | Confidentiality | `N`, `L`, `H` |
| I | Integrity | `N`, `L`, `H` |
| A | Availability | `N`, `L`, `H` |

---

## Dataset format

Both dataset directories use a file named `final.csv`. The code expects the following columns:

| Column | Description |
|---|---|
| `ID` | CVE identifier |
| `text` | Natural-language vulnerability description |
| `vectorString` | CVSS vector string |
| `av` | Attack Vector label |
| `ac` | Attack Complexity label |
| `pr` | Privileges Required label |
| `ui` | User Interaction label |
| `s` | Scope label |
| `c` | Confidentiality label |
| `i` | Integrity label |
| `a` | Availability label |
| `score` | Numerical CVSS Base Score |
| `baseSeverity` | Severity category |

### Dataset Setup (Quick Start)

To make this repository compact and easily hostable on GitHub (reducing the overall repository size from **over 250 MB to under 58 MB**), all large CSV datasets have been compressed into `.zip` files under their respective folders.

Before running any training or evaluation code, you **must extract the datasets**. We provide a one-click setup script at the root of the repository to do this automatically:

```bash
chmod +x setup_data.sh
./setup_data.sh
```

This will cleanly unzip the datasets so they are available at their expected relative paths (e.g., `Nvd/Dataset/final.csv` and `combine/Dataset/final.csv`) for the training scripts.

The metric-specific scripts access the dataset by the relative path:

```python
./Dataset/final.csv
```

Therefore, run a script from its own dataset directory (for example, from `Nvd/` or `combine/`) unless you update the path in the code.

> **Dataset verification:** the repository is intended to contain distinct NVD and Combine corpus snapshots. Verify that `Nvd/Dataset/final.csv` and `combine/Dataset/final.csv` correspond to the intended datasets before publishing or reproducing cross-dataset experiments.

---

## WSymBERT metric-specific training

There is one Python script per CVSS metric under both `Nvd/` and `combine/`.

Example:

```bash
cd Nvd
python AV.py
```

or:

```bash
cd combine
python PR.py
```

### Current script-level workflow

The metric scripts in this repository snapshot:

1. load `./Dataset/final.csv`;
2. load a metric-specific SBERT checkpoint;
3. extract up to five KeyBERT unigram keywords per description;
4. construct symbolically weighted keyword information;
5. create a metric-specific classification dataset;
6. train a weighted-pooling classifier;
7. evaluate the model on the script-defined validation split;
8. save intermediate keyword data, training statistics, predictions, and model artifacts.

### Main outputs

For a metric such as `AV`, the NVD scripts generate files following this pattern:

```text
keybert_AV_NVD.csv
W_keybert_AV_NVD.csv
epoch_results_NVD_AV.csv
validation_predictions_full_NVD_AV.csv
best_weighted_sbert_model_NVD_AV.pth
fine_tuned_weighted_sbert_NVD_AV/
```

The Combine scripts use analogous filenames containing `COMBINE`.

### Important model-path configuration

The current WSymBERT scripts contain machine-specific absolute paths in the `model_path` variable. Before running the code on another machine, replace the path with the location of the corresponding metric-specific SBERT checkpoint.

Example:

```python
model_path = "/path/to/your/metric_specific_sbert_checkpoint"
```

Do not assume that the original absolute paths embedded in the scripts exist on another system.

---

## Baseline experiments

The `wsymbert_baseline/` directory contains notebooks for re-evaluating three vulnerability-scoring baselines:

- **CVSS-BERT**
- **SecureBERT**
- **CVEDrill**

The baseline code uses a deterministic seed (`42`) and includes support for an 80/10/10 train/validation/test split.

The baseline configuration visible in the notebooks includes:

| Baseline | Main configuration in repository |
|---|---|
| CVSS-BERT | BERT-small (`google/bert_uncased_L-4_H-512_A-8`), 3 frozen-encoder epochs + 3 fine-tuning epochs, batch size 16 |
| SecureBERT | `ehsanaghaei/SecureBERT`, 10 epochs, learning rate `1e-5`, batch size 8 |
| CVEDrill | SecureBERT-based pipeline with customized TF-IDF and optional oversampling, 10 epochs, learning rate `1e-5`, batch size 8 |

The baseline notebooks expect a `final.csv` file in their configured working directory unless `data_path` is changed.

Example configuration:

```python
data_path = "final.csv"
seed = 42
train_ratio = 0.80
valid_ratio = 0.10
test_ratio = 0.10
max_length = 128
```

The notebooks save experiment artifacts such as predictions, metrics, confusion matrices, split manifests, label mappings, model checkpoints, and training histories depending on the notebook version.

`cvss_server_autorun.py` is included as an auxiliary server-oriented runner. Validate the script in the target Python environment before using it for archival experiments.

---

## Explainability and Captum evaluation

The `CODE_CAPTUM_W/` directory contains metric- and dataset-specific scripts for attribution analysis using **Captum Integrated Gradients**.

The scripts evaluate four reference configurations:

| Reference | Embedding reference | Weight reference |
|---|---|---|
| `B1` | Pad embedding | Attention-mask weight |
| `B2` | Pad embedding | All-one weight |
| `B3` | All-one embedding | Attention-mask weight |
| `B4` | All-one embedding | All-one weight |

The analysis code reports quantities including:

- convergence delta;
- completeness residual;
- infidelity;
- sensitivity;
- deletion AUC;
- insertion AUC;
- a sanity-check Spearman statistic.

The NVD scripts are named according to the CVSS metric and assigned GPU index:

```text
AV → GPU0
AC → GPU1
PR → GPU2
UI → GPU3
S  → GPU4
C  → GPU5
I  → GPU6
A  → GPU7
```

The analogous Combine scripts follow the same naming convention.

### Required inputs for Captum scripts

The Captum scripts expect trained model directories and weighted-keyword CSV files such as:

```text
fine_tuned_weighted_sbert_NVD_AV/
W_keybert_AV_NVD.csv
```

or the corresponding Combine artifacts.

If these artifacts are stored outside `CODE_CAPTUM_W/`, update the paths in the analysis scripts or copy/symlink the required files into the expected working directory.

---

## Environment

A dedicated environment is recommended.

### Example setup

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install the packages required by the repository:

```bash
pip install torch transformers sentence-transformers keybert captum \
    pandas numpy scipy scikit-learn tqdm nltk matplotlib joblib
```

For GPU execution, install a PyTorch build compatible with the CUDA version available on the target system.

> Exact package versions for the complete WSymBERT pipeline are not pinned at repository root in the current snapshot. For archival reproducibility, a frozen `requirements.txt` or environment file should be added after validating the final release environment.

---

## Suggested execution order

A reproducibility-oriented workflow is:

```text
1. Verify the intended NVD / Combine dataset files
2. Configure the metric-specific SBERT checkpoint paths
3. Run the eight WSymBERT metric scripts for the selected corpus
4. Collect metric predictions / model artifacts
5. Run the baseline notebooks on the intended evaluation corpus
6. Run the Captum scripts using the trained WSymBERT artifacts
7. Aggregate predictive and explainability results for the manuscript tables
8. Convert the eight predicted CVSS metrics to a numerical Base Score with the CVSS calculator when required
```

Because the repository contains multiple generations of experimental scripts, use the exact script/configuration associated with the result being reproduced and record that configuration in any reported experiment.

---

## Reproducibility notes

For research-grade reproducibility, record at least:

- dataset snapshot and hash;
- CVSS version/filtering criteria;
- metric being trained;
- random seed;
- train/validation/test split identifiers;
- base SBERT checkpoint;
- package versions;
- CUDA/PyTorch versions;
- GPU model;
- training hyperparameters;
- generated model checkpoint;
- evaluation configuration;
- Captum reference configuration.

The baseline notebooks already expose deterministic seed handling and split configuration. The WSymBERT and Captum scripts should likewise be archived together with the exact model artifacts and dataset snapshots used to produce a reported table.

---

## Paper

**WSymBERT: A Weighted Neuro-Symbolic Model for Interpretable CVSS Prediction**

Authors:

- Seyedeh Leili Mirtaheri
- Amirhossein Majd
- Reza Shahbazian
- Georgios Spathoulas
- Aida Akbarzadeh
- Andrea Pugliese

The formal citation/DOI should be added here after publication.

### Citation

Until the final bibliographic record is available, please cite the manuscript by title and authors. Replace this block with the publisher-provided BibTeX after publication.

```bibtex
@article{wsymbert,
  title   = {WSymBERT: A Weighted Neuro-Symbolic Model for Interpretable CVSS Prediction},
  author  = {Mirtaheri, Seyedeh Leili and Majd, Amirhossein and Shahbazian, Reza and Spathoulas, Georgios and Akbarzadeh, Aida and Pugliese, Andrea},
  note    = {Manuscript; bibliographic details to be updated after publication}
}
```

---

## Contact

For questions about the manuscript or repository, use the corresponding-author contact provided with the paper:

**Seyedeh Leili Mirtaheri**  
Department of Informatics, Modeling, Electronics and System Engineering (DIMES)  
University of Calabria, Italy  
Email: `leili.mirtaheri@dimes.unical.it`

---

## License

This repository is licensed under the MIT License - see the LICENSE file for details. The datasets are distributed under the Creative Commons Attribution 4.0 International (CC-BY-4.0) License.

---

## Acknowledgment

If you use this repository in academic work, please cite the associated WSymBERT manuscript and the original publications corresponding to any baseline models used in your experiments.
