# Real-Time Cybersecurity Threat Detection in Telecommunications Using Machine Learning

Master's thesis (Data Science), University of Europe for Applied Sciences, Potsdam.
Author: Rohit Bhartani

This repository holds the LaTeX source, figures, and Python pipeline for a thesis on flow-based network intrusion detection. It asks whether classical machine learning models can separate benign from malicious traffic accurately and fast enough for near-real-time use, using the CIC-IDS2017 benchmark as a stand-in for IP-layer telecom traffic.

## Key results

| Model | Test accuracy | Macro F1 | Latency (ms/flow) |
|---|---|---|---|
| Random Forest | 99.66% | 0.9968 | 0.00932 |
| Decision Tree | 99.41% | 0.9942 | 0.00027 |
| Logistic Regression | 98.06% | 0.9803 | 0.00043 |
| SVM (RBF) | 97.85% | 0.9782 | 0.21738 |

- Random Forest cross-validated macro F1: 0.9969 ± 0.0007 (5-fold); macro ROC AUC 0.9999.
- 5,244 duplicate flows were removed before the train/test split to prevent leakage (39,731 flows, 31,784 train / 7,947 test, 78 features, 9 classes).
- Removing `Destination Port` costs only 0.16 accuracy points (99.66% to 99.50%).
- An Isolation Forest trained on benign traffic only reached 0.978 precision but 0.464 recall.

## Research questions

1. Which flow features are most discriminative?
2. How do Decision Tree, Random Forest, SVM, and Logistic Regression compare?
3. What is the per-flow inference latency, and is it viable for real-time use?
4. Is the accuracy genuine (overfitting, ablation checks), and how does an unsupervised detector compare?

## Repository layout

```
thesis/    LaTeX source (main.tex, ref.bib, uethesis.cls, ue-logo.pdf, figures/) and compiled PDF
code/      Python pipeline: data prep, model training/evaluation, figure and notebook generation
```

## Reproducing the results

1. Download CIC-IDS2017 (MachineLearningCVE CSVs) from the Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/ids-2017.html
2. Build the balanced working set (5,000 flows per class, Heartbleed excluded) and save it as `Final_Thesis_Dataset.csv` next to the scripts.
3. Install dependencies: `pip install pandas numpy scikit-learn matplotlib seaborn`
4. Run `python code/run_pipeline.py` (or `stage1_prep.py` then `stage2_models.py`). All runs use random seed 42.

The dataset and intermediate `.npy` arrays are not included because of their size.

## Building the thesis PDF

```
cd thesis
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Do not modify `uethesis.cls` or `ue-logo.pdf`; they are the university template.

## Limitations

CIC-IDS2017 is an enterprise-LAN capture, not telecom-core traffic (no SS7, GTP, Diameter, or RAN signalling). `Destination Port` dominates feature importance on this dataset, and latency figures cover model inference only, not packet capture or feature extraction.

## Data and citation

Dataset: Sharafaldin, Lashkari, Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP 2018.

## License

Code is released under the MIT License; the thesis text is © Rohit Bhartani. Add a LICENSE file if you want to publish under different terms.
