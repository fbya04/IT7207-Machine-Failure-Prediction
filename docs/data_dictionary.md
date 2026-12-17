# Data Dictionary

## Dataset
The project uses the synthetic AI4I 2020 Predictive Maintenance Dataset.

## Model input features

| Feature | Description | Data type | Unit |
|---|---|---|---|
| Type | Machine product quality type (L, M, H) | Categorical | N/A |
| Air temperature [K] | Ambient air temperature | Numeric | Kelvin |
| Process temperature [K] | Machine process temperature | Numeric | Kelvin |
| Rotational speed [rpm] | Machine rotational speed | Numeric | RPM |
| Torque [Nm] | Operating torque | Numeric | Newton-metre |
| Tool wear [min] | Accumulated tool wear | Numeric | Minutes |

## Target
`Machine failure`: 0 = No Failure; 1 = Machine Failure.

## Excluded columns
- UDI and Product ID: record/product identifiers.
- TWF, HDF, PWF, OSF and RNF: failure-mode indicators excluded to prevent target-related information leakage.

## Prediction output

| Output | Description |
|---|---|
| prediction | Predicted machine failure class (0 or 1) |
| failure_probability | Estimated probability of machine failure |

The classification threshold is 0.25, selected using validation F1-score.

## Input format
The inference script accepts headerless CSV with `text/csv` content type. The six values must appear in this order: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min].

## Preprocessing
The categorical `Type` feature is transformed using the encoder fitted during model training. Numeric features retain their original units. The transformed columns are arranged in the saved model's feature order, and the same preprocessing components are reused during inference.
