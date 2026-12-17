import io
import numpy as np
import pandas as pd


def validate_readings(readings, raw_input_features):

    if not isinstance(readings, dict):
        raise TypeError(
            "Readings must be supplied as a dictionary"
        )

    expected = list(raw_input_features)

    missing = [
        name for name in expected
        if name not in readings
    ]

    extra = [
        name for name in readings
        if name not in expected
    ]

    if missing:
        raise ValueError(f"Missing fields: {missing}")

    if extra:
        raise ValueError(f"Unexpected fields: {extra}")

    if readings["Type"] not in ["L", "M", "H"]:
        raise ValueError("Type must be L, M or H")

    cleaned = {"Type": readings["Type"]}

    for name in expected:

        if name == "Type":
            continue

        try:
            value = float(readings[name])

        except (TypeError, ValueError):
            raise ValueError(
                f"{name} must be numeric"
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{name} must be finite"
            )

        cleaned[name] = value

    return {
        name: cleaned[name]
        for name in expected
    }


def prepare_batch_frame(
    readings_list,
    raw_input_features
):

    validated = [
        validate_readings(item, raw_input_features)
        for item in readings_list
    ]

    if not validated:
        raise ValueError(
            "At least one record is required"
        )

    return pd.DataFrame(
        validated,
        columns=raw_input_features
    )


def prepare_csv_payload(
    readings_list,
    raw_input_features
):

    frame = prepare_batch_frame(
        readings_list,
        raw_input_features
    )

    return frame.to_csv(
        index=False,
        header=False
    )


def predict_local(readings, bundle):

    validated = validate_readings(
        readings,
        bundle["raw_input_features"]
    )

    raw_frame = pd.DataFrame(
        [validated],
        columns=bundle["raw_input_features"]
    )

    encoder = bundle["encoder"]

    encoded = encoder.transform(
        raw_frame[["Type"]]
    )

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    encoded_frame = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(
            ["Type"]
        )
    )

    numeric_frame = raw_frame[
        bundle["numeric_features"]
    ].reset_index(drop=True)

    prepared = pd.concat(
        [encoded_frame, numeric_frame],
        axis=1
    )

    prepared = prepared[
        bundle["feature_order"]
    ]

    failure_index = list(
        bundle["model"].classes_
    ).index(1)

    score = float(
        bundle["model"].predict_proba(
            prepared
        )[0, failure_index]
    )

    prediction = int(
        score >= bundle["threshold"]
    )

    return {
        "prediction": prediction,
        "failure_score": score,
        "model_version": bundle["model_version"]
    }


def submit_batch_transform(
    readings_list,
    transformer,
    s3_client,
    sagemaker_client,
    bucket,
    input_key,
    model_version,
    raw_input_features
):

    # Validate all input records
    readings_list = list(readings_list)

    payload = prepare_csv_payload(
        readings_list,
        raw_input_features
    )

    # Upload validated raw features
    s3_client.put_object(
        Bucket=bucket,
        Key=input_key,
        Body=payload.encode("utf-8"),
        ContentType="text/csv"
    )

    input_uri = f"s3://{bucket}/{input_key}"

    # Submit actual cloud inference
    transformer.transform(
        data=input_uri,
        content_type="text/csv",
        split_type="Line",
        wait=True
    )

    job_name = (
        transformer.latest_transform_job.name
    )

    job_info = (
        sagemaker_client.describe_transform_job(
            TransformJobName=job_name
        )
    )

    if job_info["TransformJobStatus"] != "Completed":
        raise RuntimeError(
            "Batch Transform did not complete"
        )

    output_uri = job_info[
        "TransformOutput"
    ]["S3OutputPath"]

    output_location = output_uri.replace(
        "s3://", "", 1
    )

    output_bucket, _, output_prefix = (
        output_location.partition("/")
    )

    # Identify the exact expected output file
    input_filename = input_key.rsplit("/", 1)[-1]

    output_key = "/".join(
        part for part in [
            output_prefix.rstrip("/"),
            input_filename + ".out"
        ]
        if part
    )

    result_object = s3_client.get_object(
        Bucket=output_bucket,
        Key=output_key
    )

    results = pd.read_csv(
        io.BytesIO(
            result_object["Body"].read()
        ),
        header=None
    )

    if results.shape != (len(readings_list), 2):
        raise RuntimeError(
            "Unexpected prediction output shape"
        )

    results.columns = [
        "prediction",
        "failure_probability"
    ]

    if not results["prediction"].isin([0, 1]).all():
        raise RuntimeError(
            "Invalid prediction class"
        )

    if not np.isfinite(
        results["failure_probability"]
    ).all():
        raise RuntimeError(
            "Non-finite failure score"
        )

    if not results[
        "failure_probability"
    ].between(0, 1).all():
        raise RuntimeError(
            "Failure score outside valid range"
        )

    results["prediction"] = (
        results["prediction"].astype(int)
    )

    results["model_version"] = model_version

    return results
