# Pancreatic Cancer Detection Using Machine Learning and Deep Learning

This repository contains four related experimental versions exploring
pancreatic cancer detection using clinical and biomarker data from the
Debernardi dataset. The experiments compare multiclass classification
and binary cancer detection, using classical machine-learning and
neural-network approaches.

> **Research disclaimer:** These experiments are for educational and
> research purposes only. They are not clinically validated and must not
> be used for diagnosis, screening, or treatment decisions.

## Project versions

  ---------------------------------------------------------------------------
  Version          Task             Main approach          Best reported test
                                                                     accuracy
  ---------------- ---------------- ------------------- ---------------------
  Study 1          Three-class:     Classical ML and               **79.66%**
                   Control, Benign, neural networks     
                   PDAC                                 

  Study 2          Three-class:     Broad model                    **78.81%**
                   Control, Benign, comparison,         
                   PDAC             including ensembles 
                                    and neural networks 

  Study 3          Binary: No       Classical ML and               **94.92%**
                   Cancer vs Cancer deep learning       

  Version 2.2      Binary: No       Leakage-conscious              **93.22%**
                   Cancer vs Cancer ML workflow with    
                                    model tuning and    
                                    ensemble evaluation 
  ---------------------------------------------------------------------------

The results are from separate experiments and should not be interpreted
as a direct leaderboard. The tasks, data splits, preprocessing,
validation procedures, and model-selection strategies differ.

## Classification tasks

### Three-class classification (Studies 1 and 2)

The models distinguish among:

-   **Control:** healthy/control samples
-   **Benign:** benign pancreatic conditions
-   **PDAC:** pancreatic ductal adenocarcinoma

### Binary classification (Study 3 and Version 2.2)

The target is grouped into two classes:

-   **No Cancer:** Control + Benign
-   **Cancer:** PDAC

Combining Control and Benign into one negative class changes the
prediction task. Binary accuracy is therefore not directly comparable
with three-class accuracy.

## Dataset and input features

The experiments use the Debernardi pancreatic cancer dataset. The eight
principal predictors used in the described workflows are:

1.  Age
2.  Sex
3.  Plasma CA19-9
4.  Creatinine
5.  LYVE1
6.  REG1B
7.  TFF1
8.  REG1A

Identifiers and target-related or cohort-description fields are excluded
from model inputs where specified to reduce leakage risk. Dataset
preparation and exact preprocessing vary by notebook version.

## Reported results

### Study 1

-   Task: three-class classification.
-   Best reported model: Gradient Boosting.
-   Test accuracy: **79.66%**.
-   Balanced accuracy: **79.79%**.
-   Macro-F1: **79.57%**.
-   ROC-AUC: **92.78%**.

### Study 2

-   Task: three-class classification.
-   Best reported test accuracy: Voting ensemble, **78.81%** (93 correct
    predictions out of 118).
-   Best reported macro-F1: Voting ensemble, **78.66%**.
-   Highest reported ROC-AUC: Random Forest, **92.27%**.
-   Models compared include Decision Tree, Random Forest, Naive Bayes,
    Gradient Boosting, Stacking, Voting, CNN, DNN, RNN, and MLP.

### Study 3

-   Task: binary cancer vs no-cancer classification.
-   Best reported test accuracy: Gradient Boosting and CatBoost, tied at
    **94.92%**.
-   Gradient Boosting balanced accuracy: **94.33%**.
-   Gradient Boosting macro-F1: **94.33%**.
-   Gradient Boosting ROC-AUC: **98.69%**.

### Version 2.2

-   Task: binary cancer vs no-cancer classification.
-   Best reported test accuracy: **93.22%**.
-   Reported cancer recall: **95%**.
-   This version emphasizes leakage-conscious evaluation and a separate
    holdout assessment.

Reported metrics summarize the supplied experiment outputs. Consult the
corresponding notebook and result files for the full model-level metrics
and exact experimental configuration.

## Methodology overview

Depending on the version, the workflow includes:

1.  Load the dataset.
2.  Define the target labels for either three-class or binary
    classification.
3.  Select the permitted clinical and biomarker predictors.
4.  Split the data into training, validation, and/or test subsets.
5.  Fit preprocessing steps using training data only where the
    notebook's leakage-safe workflow applies.
6.  Train and tune candidate machine-learning and deep-learning models.
7.  Compare models using appropriate classification metrics.
8.  Evaluate the selected model on held-out data.
9.  Export metrics, comparison tables, charts, and architecture
    diagrams.

Preprocessing can include missing-value imputation, scaling, categorical
encoding, and log transformation of skewed biomarker measurements. Refer
to each notebook for its exact implementation; do not assume every
version uses an identical pipeline.

## Metrics

-   **Accuracy:** proportion of all predictions that are correct.
-   **Precision:** proportion of predicted positive cases that are truly
    positive.
-   **Recall / Sensitivity:** proportion of actual positive cases
    correctly identified.
-   **Specificity:** proportion of actual negative cases correctly
    identified.
-   **F1-score:** harmonic mean of precision and recall.
-   **Macro-F1:** average F1 across classes, giving each class equal
    weight.
-   **Balanced accuracy:** average recall across classes.
-   **ROC-AUC:** ability to rank positive cases above negative cases
    across thresholds.

For medical detection research, accuracy alone is insufficient. False
negatives, sensitivity, specificity, class-level performance, confidence
intervals, and external validation are especially important.

## Repository structure

A suggested organization is:

``` text
repository/
├── datasets/
│   └── README.md
├── notebooks/
│   ├── Study_1_Three_Class_ML_DL.ipynb
│   ├── Study_2_Model_Comparison.ipynb
│   ├── Study_3_Binary_ML_DL.ipynb
│   └── Version_2.2_Binary_Leakage_Safe.ipynb
├── models/
├── reports/
│   ├── Study_1_Concise_Research_Report.pdf
│   ├── Study_2_Concise_Research_Report.pdf
│   ├── Study_3_Concise_Research_Report.pdf
│   └── Version_2.2_Research_Report.pdf
├── diagrams/
├── results/
├── src/
└── README.md
```

The filenames above are suggested labels. Adjust them to match the
actual files committed to the repository. Do not commit private,
restricted, or otherwise unauthorized dataset files. If the dataset
cannot be redistributed, provide instructions for obtaining it from its
authorized source.

## Requirements

The exact packages depend on the notebook. A typical environment may
require:

-   Python 3.10+
-   NumPy
-   pandas
-   scikit-learn
-   Matplotlib
-   Seaborn
-   XGBoost
-   CatBoost
-   TensorFlow / Keras
-   Optuna (for experiments that use hyperparameter optimization)
-   Jupyter Notebook or Google Colab

Install the packages used by a particular notebook, for example:

``` bash
pip install numpy pandas scikit-learn matplotlib seaborn xgboost catboost tensorflow optuna jupyter
```

## How to run

1.  Clone or download this repository.
2.  Install the dependencies required by the notebook you want to run.
3.  Open the relevant notebook in Jupyter or Google Colab.
4.  Upload or mount the dataset when prompted, or update the dataset
    path in the notebook.
5.  Run the notebook cells in order.
6.  Review the generated evaluation metrics, result files, charts, and
    diagrams.

Check each notebook's first setup and data-loading cells before running.
Dataset filenames and upload prompts may differ between versions.

## Limitations and responsible use

-   The experiments use a limited dataset and may not generalize to
    other hospitals, populations, or clinical settings.
-   Missing biomarker values and class distributions can affect model
    performance.
-   A high ROC-AUC or accuracy does not establish clinical usefulness.
-   Results may vary with random seeds, data splits, preprocessing, and
    tuning.
-   Some neural architectures may not be a natural fit for tabular data.
-   Independent external validation, calibration, confidence intervals,
    and detailed class-specific error analysis are needed before any
    clinical interpretation.
-   These models are not medical devices and are not intended to replace
    professional medical judgment.

## Acknowledgment

The experiments are based on the Debernardi pancreatic cancer dataset
and the accompanying research workflow used in the project. Cite the
original dataset and publication according to their official citation
requirements when reusing the data.

## License

Add a license file before describing this repository as open source.
Also verify that the dataset's terms permit redistribution before
including any dataset files.
