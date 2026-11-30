# Clinical Significance Predictor

Predicts whether a missense variant is pathogenic (causes disease) or benign (harmless). A missense variant is a single DNA letter change that swaps one amino acid in a protein for another. Likely pathogenic counts as pathogenic, and likely benign counts as benign. Uncertain variants are not scored.

The models train on variants that ClinVar experts have already labeled, then predict variants from genes they have never seen.

This project started from a feature left out of a web app built during a summer internship at Tevard Biosciences. It is a standalone model built for an AI course, with no company code or data.

## Final results (test set, 28,380 variants from unseen genes)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic regression | 65.7% | 44.5% | 56.6% | 0.498 | 0.694 |
| MLP | 70.9% | 51.3% | 65.7% | 0.576 | 0.760 |
| **CNN** | **73.4%** | **54.7%** | **66.8%** | **0.602** | **0.787** |

Always guessing benign gets 69.9% accuracy on the test set, so precision, recall, F1, and ROC AUC are the fairer scores.

**Main finding:** the CNN, which sees the amino acids around each change, beat both models that only see what changed and where.

## Data

* **ClinVar** variant summary: public archive of human genetic variants
* **UniProt** reviewed human proteins: protein sequences

**Cleaning steps**

| Step | Rows left |
|---|---|
| Loaded 7 of 43 columns | 9,356,209 |
| Kept GRCh38 and single letter changes | 4,292,523 |
| Kept missense only (dropped nonsense, frameshift, no change) | 2,575,549 |
| Kept pathogenic, likely pathogenic, benign, likely benign | 219,586 |
| Dropped "no assertion criteria provided" | 203,435 |
| Removed duplicate variants | 203,396 |
| Found a UniProt sequence for the gene | 201,984 |
| Kept the 20 standard amino acids | 201,757 |
| Kept rows where the sequence matches the old amino acid | **187,906** |

**Final data:** 128,744 benign and 59,162 pathogenic variants, across 14,746 genes.

**Split by gene** (70 / 15 / 15 of genes, seed 42), so no gene appears in more than one set:

| Set | Variants |
|---|---|
| Train | 133,421 |
| Validation | 26,105 |
| Test | 28,380 |

## Models

* **Logistic regression:** baseline, built from scratch in NumPy and PyTorch tensors, following the textbook formulas
* **MLP:** neural network in PyTorch, same 41 inputs as logistic regression
* **CNN:** main model in PyTorch, sees a window of 21 amino acids around each change

All 3 use class weights, so pathogenic variants count about 2.12 times as much as benign ones during training.

## How to run

**Setup**

python3 -m venv .ai_venv

source .ai_venv/bin/activate

pip install numpy pandas matplotlib scikit-learn

pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/rocm7.2

For an AMD RX 6600 on Linux, set `HSA_OVERRIDE_GFX_VERSION=10.3.0` before importing torch.

**Download data**

mkdir -p data

wget -P data https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz

wget -O data/uniprot_human.fasta.gz "https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=fasta&query=%28organism_id%3A9606%29+AND+%28reviewed%3Atrue%29"