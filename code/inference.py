import os
import io
import joblib
import numpy as np
import pandas as pd

def model_fn(model_dir):
    return joblib.load(
        os.path.join(model_dir, "final_model_bundle.joblib")
    )

def input_fn(request_body, request_content_type):
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")

    if request_content_type == "text/csv":
        return pd.read_csv(
            io.StringIO(request_body),
            header=None
        )

    raise ValueError("Unsupported content type")

def predict_fn(input_data, bundle):
    if input_data.shape[1] != len(bundle["raw_input_features"]):
        raise ValueError("Input must contain exactly six feature columns")

    input_data = input_data.copy()
    input_data.columns = bundle["raw_input_features"]

    encoder = bundle["encoder"]
    encoded = encoder.transform(input_data[["Type"]])

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    encoded_columns = encoder.get_feature_names_out(["Type"])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoded_columns,
        index=input_data.index
    )
    numeric_df = input_data[bundle["numeric_features"]].copy()
    prepared = pd.concat([encoded_df, numeric_df], axis=1)
    prepared = prepared[bundle["feature_order"]]

    probabilities = bundle["model"].predict_proba(
        prepared
    )[:, list(bundle["model"].classes_).index(1)]

    predictions = (probabilities >= bundle["threshold"]).astype(int)
    return np.column_stack([predictions, probabilities])

def output_fn(prediction, accept):
    result = pd.DataFrame(
        prediction,
        columns=["prediction", "failure_probability"]
    )
    return result.to_csv(index=False, header=False), "text/csv"
