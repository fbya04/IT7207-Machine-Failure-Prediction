# IT7207 – Machine Failure Prediction

## Cloud-Based Predictive Maintenance Using Random Forest and AWS SageMaker Batch Transform

### 1. Project Overview

This project develops a cloud-based machine failure prediction system using the AI4I 2020 Predictive Maintenance Dataset. It applies a Random Forest classification model to identify potential machine failures based on operational and sensor-related features.

The solution integrates Python, Scikit-learn, Amazon SageMaker, and AWS S3 to demonstrate an end-to-end machine learning workflow, from data preparation and model development to cloud-based batch inference and evaluation.

### 2. Project Objectives

- Explore and prepare industrial predictive maintenance data.
- Develop a Random Forest classification model.
- Address class imbalance using balanced class weights.
- Optimize the classification threshold using validation F1-score.
- Deploy the trained model through Amazon SageMaker Batch Transform.
- Compare local and AWS predictions to verify consistency.
- Evaluate model performance using classification metrics.

### 3. Dataset Description

**Dataset:** AI4I 2020 Predictive Maintenance Dataset.

The model uses six input features:

| Feature | Description |
|---|---|
| Type | Machine product quality type |
| Air temperature [K] | Ambient air temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Operating torque |
| Tool wear [min] | Accumulated tool wear |

**Target variable:** Machine failure

- 0 – No Failure
- 1 – Machine Failure

Failure-mode indicators were excluded from the model inputs to avoid target-related information leakage.

For additional details, see `docs/data_dictionary.md`.

### 4. Model Development

A Random Forest Classifier was selected for the binary classification task.

**Model configuration:**

- Algorithm: Random Forest Classifier
- Number of estimators: 300
- Max features: sqrt
- Class weight: balanced
- Random state: 42

Categorical preprocessing was performed using an encoder, while numerical features were retained in their original units.

The classification threshold was optimized using validation data.

**Selected threshold: 0.25**

The best validation F1-score was 0.6667.

### 5. Model Evaluation

The final model was evaluated on the held-out test dataset.

| Metric | Final Test Result |
|---|---:|
| Accuracy | 97.60% |
| Precision | 63.64% |
| Recall | 68.63% |
| F1-score | 66.04% |

**Confusion Matrix:**

| | Predicted No Failure | Predicted Failure |
|---|---:|---:|
| Actual No Failure | 1429 | 20 |
| Actual Failure | 16 | 35 |

The results demonstrate that the model can identify machine failure cases while maintaining high overall accuracy.

### 6. AWS Cloud Deployment

The trained model was integrated with Amazon SageMaker using the Scikit-learn inference framework.

The deployment workflow included:

1. Saving the trained model and preprocessing components.
2. Uploading the model archive to Amazon S3.
3. Configuring the SageMaker Scikit-learn model.
4. Implementing custom inference functions in `inference.py`.
5. Creating SageMaker Batch Transform jobs.
6. Processing input CSV files stored in Amazon S3.
7. Retrieving and evaluating prediction outputs.

The project uses Batch Transform for batch inference rather than a continuously running real-time endpoint.

### 7. Batch Transform Results

The final full batch prediction processed 1,500 records.

| Result | Records |
|---|---:|
| No Failure Predictions | 1,445 |
| Machine Failure Predictions | 55 |
| Total Records | 1,500 |

Local and AWS prediction results were compared.

**Verification results:**

- Total records compared: 1,500
- Matching predictions: 1,500
- Mismatched predictions: 0
- Prediction agreement: 100%
- Maximum probability difference: approximately 8.33 × 10⁻¹⁷

These results confirm that the AWS inference pipeline reproduced the local model predictions.

### 8. Repository Structure

```text
IT7207-Machine-Failure-Prediction/
│
├── code/
│   ├── client.py
│   ├── inference.py
│   └── requirements.txt
│
├── data/
│   └── example_input.csv
│
├── docs/
│   └── data_dictionary.md
│
├── notebooks/
│   └── IT7207_Capstone.ipynb
│
├── tests/
│   └── test_inference.py
│
├── .gitignore
└── README.md
```

### 9. Running the Project

**Requirements:**

- Python 3
- Pandas
- NumPy
- Scikit-learn
- Joblib
- AWS account with appropriate SageMaker and S3 permissions

**Install dependencies:**

```bash
pip install -r code/requirements.txt
```

**Run inference unit tests:**

```bash
python -m unittest discover -s tests -v
```

The example input file is available at:

`data/example_input.csv`

The inference pipeline expects six comma-separated input values without a header row and uses the `text/csv` content type.

### 10. Limitations

- The AI4I 2020 dataset is synthetic and may not fully represent real industrial operating conditions.
- The model has not been validated using live industrial sensor data.
- The system predicts failure status rather than estimating remaining useful life.
- Model performance may vary when applied to different machines or operating environments.
- The training and inference environments used different Scikit-learn versions. Successful Batch Transform execution and prediction consistency were verified, but matching library versions is recommended for future deployments.

### 11. Conclusion

This project demonstrates an end-to-end machine learning workflow for predictive maintenance using Random Forest and AWS SageMaker Batch Transform.

The successful processing of 1,500 records and 100% agreement between local and AWS predictions demonstrate the consistency of the deployed inference pipeline.

The project provides a foundation for further development of cloud-based predictive maintenance solutions.

---

**Course:** IT7207 – Capstone Project

**Project:** Machine Failure Prediction

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Amazon SageMaker, Amazon S3, Jupyter Notebook and GitHub.
