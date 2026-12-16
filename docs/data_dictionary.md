
# Data Dictionary

## 1. Project Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset.

The dataset contains synthetic industrial machine operating records designed for predictive maintenance analysis.

## 2. Model Input Features

The following six features are used by the trained Random Forest model.

| Feature | Description | Data Type | Unit |
|---|---|---|---|
| Type | Machine product quality type (L, M, H) | Categorical | N/A |
| Air temperature [K] | Ambient air temperature | Numeric | Kelvin |
| Process temperature [K] | Machine process temperature | Numeric | Kelvin |
| Rotational speed [rpm] | Rotational speed of the machine | Numeric | RPM |
| Torque [Nm] | Operating torque | Numeric | Newton-metre |
| Tool wear [min] | Accumulated tool wear | Numeric | Minutes |

## 3. Target Variable

| Variable | Description | Values |
|---|---|---|
| Machine failure | Indicates whether a machine failure occurred | 0 = No Failure, 1 = Machine Failure |

## 4. Excluded Dataset Columns

The following columns are not used as model input features:

- UDI: Unique record identifier.
- Product ID: Unique product identifier.
- TWF: Tool Wear Failure indicator.
- HDF: Heat Dissipation Failure indicator.
- PWF: Power Failure indicator.
- OSF: Overstrain Failure indicator.
- RNF: Random Failure indicator.

The failure-mode indicators are excluded to prevent target-related information leakage.

## 5. Prediction Output

The inference pipeline returns two columns:

| Output | Description |
|---|---|
| prediction | Predicted machine failure class (0 or 1) |
| failure_probability | Estimated probability of machine failure |

The classification threshold is set to 0.25, based on validation F1-score optimization.

## 6. Input Format

The inference endpoint accepts CSV input using the `text/csv` content type.

The input must contain six values in the following order:

1. Type
2. Air temperature [K]
3. Process temperature [K]
4. Rotational speed [rpm]
5. Torque [Nm]
6. Tool wear [min]

The CSV input does not include a header row.

## 7. Preprocessing

The categorical Type feature is transformed using the encoder fitted during model training.

Numerical features are retained in their original units.

The transformed features are arranged in the exact feature order expected by the trained model.

The same preprocessing components are reused during inference.
