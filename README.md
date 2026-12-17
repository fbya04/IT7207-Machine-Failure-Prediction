# IT7207 -- Machine Failure Prediction

## Cloud-Based Predictive Maintenance Using Random Forest and AWS SageMaker Batch Transform

This project develops a machine-failure classification workflow using
the UCI AI4I 2020 Predictive Maintenance Dataset. A Random Forest model
is trained in the approved SageMaker notebook environment and deployed
for batch inference using Amazon SageMaker Batch Transform.

**GitHub repository:**
https://github.com/fbya04/IT7207-Machine-Failure-Prediction

## Project workflow

1.  Explore and prepare the AI4I 2020 dataset.
2.  Use six operational features and exclude identifiers and
    failure-mode indicators from model inputs.
3.  Split the data into stratified training, validation and test sets
    (70/15/15, random state 42).
4.  Train a Random Forest classifier with 300 estimators and balanced
    class weights.
5.  Select the classification threshold using validation F1-score
    (selected threshold: 0.25).
6.  Package the saved model and preprocessing components.
7.  Run batch inference with SageMaker Batch Transform.
8.  Compare local and AWS predictions and evaluate the held-out test
    results.

## Repository structure

``` text
IT7207-Machine-Failure-Prediction/
├── code/
│   ├── client.py
│   ├── inference.py
│   └── requirements.txt
├── data/
│   └── example_input.csv
├── docs/
│   └── data_dictionary.md
├── notebooks/
│   └── IT7207_Capstone.ipynb
├── tests/
│   ├── test_client.py
│   └── test_inference.py
├── .gitignore
├── README.md
└── sanitize_public_notebook.py
```

## Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset** from
the UCI Machine Learning Repository (DOI:
[10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0).

The full dataset is not stored in this repository. Download it from UCI
and place the CSV in the project working directory as `ai4i2020.csv`
before running the notebook.

The six model inputs are `Type`, `Air temperature [K]`,
`Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]` and
`Tool wear [min]`. The target is `Machine failure` (0 = no failure, 1 =
failure). UDI, Product ID and the failure-mode indicators are excluded
from the predictors to avoid target-related information leakage. See
[docs/data_dictionary.md](docs/data_dictionary.md) for the input schema
and output format.

## Model and evaluation

The final Random Forest configuration uses 300 estimators,
`max_features="sqrt"`, balanced class weights and `random_state=42`. The
classification threshold was selected on validation data only.

The final model achieved the following results on the 1,500-record
held-out test set:

  Test metric     Result
  ------------- --------
  Accuracy        97.60%
  Precision       63.64%
  Recall          68.63%
  F1-score        66.04%

The majority-class baseline achieved 96.60% accuracy but did not
identify any machine failures. The Random Forest model therefore
provides substantially better failure detection than accuracy alone
would indicate.

The final test-set confusion matrix was:

                        Predicted No Failure   Predicted Failure
  ------------------- ---------------------- -------------------
  Actual No Failure                    1,429                  20
  Actual Failure                          16                  35

The final AWS Batch Transform job processed 1,500 held-out records.
Local and AWS predictions matched for all 1,500 records (zero
mismatches); the maximum probability difference was approximately 8.33 ×
10⁻¹⁷.

## Installation and tests

Use Python 3 and install the pinned inference dependencies from the
repository root:

``` bash
pip install -r code/requirements.txt
```

Run the local unit tests from the repository root:

``` bash
python -m unittest discover -s tests -v
```

The tests cover client-side input validation and batch preparation,
feature ordering, headerless CSV formatting, local prediction
thresholding, SageMaker inference input/output handling and Batch
Transform result parsing. The sample input is available at
`data/example_input.csv`.

The local unit tests do not require AWS credentials.

## Software environment

The notebook was executed using the `conda_python3` kernel with the
following recorded environment:

  Component       Version
  --------------- ---------
  Python          3.10.20
  Scikit-learn    1.7.2
  NumPy           1.26.4
  Pandas          2.3.3
  SciPy           1.15.3
  Joblib          1.6.0
  Threadpoolctl   3.8.0
  SageMaker SDK   2.257.9

The SageMaker inference environment used the Scikit-learn 1.4-2 CPU
Python 3 base container image. The final installed Scikit-learn version
inside the inference container was not independently verified. Although
the saved model loaded and the batch predictions matched the local
predictions in the tested run, future deployments should verify the
installed library versions and maintain compatible training and
inference environments to reduce serialization and reproducibility
risks.

## Example inference input and output

The inference client accepts six raw features in this order:

1.  `Type`
2.  `Air temperature [K]`
3.  `Process temperature [K]`
4.  `Rotational speed [rpm]`
5.  `Torque [Nm]`
6.  `Tool wear [min]`

Example headerless CSV input:

``` csv
L,296.2,306.9,1526,34.9,140
```

The inference output contains two fields:

-   `prediction`: `0` (No Failure) or `1` (Failure), based on the
    selected classification threshold.
-   `failure_probability`: the Random Forest `predict_proba` score for
    the failure class.

The failure score is the model's estimated class score and is not
claimed to be a calibrated probability.

## AWS batch inference

The notebook documents the cloud workflow. Run its AWS sections in an
authorised SageMaker environment with the required SageMaker and S3
permissions. Configure an approved AWS Academy S3 bucket in the notebook
before running cloud cells. Do not place AWS credentials,
account-specific identifiers or private bucket names in the public
repository.

The project uses **SageMaker Batch Transform**, not a continuously
running real-time endpoint. Reproducing cloud deployment therefore
requires an AWS account or lab environment with appropriate permissions.

## Reproducibility and security

-   The train/validation/test split and model configuration are
    documented in the notebook.
-   The fitted encoder, feature order, model and selected threshold are
    saved together in the model bundle used for inference.
-   Dependency versions are pinned in `code/requirements.txt`.
-   Unit tests can be run locally without AWS credentials.
-   `sanitize_public_notebook.py` replaces private bucket identifiers
    and redacts AWS resource ARNs before the notebook is published.
-   `.gitignore` excludes credentials, environment files, generated
    model artifacts, batch outputs and local dataset files.
-   The full source dataset is obtained separately from UCI and is not
    committed to this public repository.

## Cleanup

The project used SageMaker Batch Transform rather than a continuously
running real-time endpoint. No real-time endpoint was created.

The notebook attempted to delete the four SageMaker model resources
associated with the completed jobs. However, the deletion requests were
denied because the AWS Academy execution role did not have the required
permissions. Therefore, deletion of those model resources was not
confirmed. The tutor or an AWS administrator must verify or complete any
remaining cleanup where permissions allow.

The model artifacts and inference results required for reproducibility
and assessment evidence were retained in S3. Any remaining cloud
resources should be checked in the AWS account to avoid unintended
ongoing storage or resource charges.

## Limitations

The AI4I dataset is synthetic and does not represent all real industrial
operating conditions. The model predicts failure status for an
individual record; it does not estimate remaining useful life. Further
validation with live equipment data is required before operational use.
