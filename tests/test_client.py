import io
import unittest
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

client_path = Path(__file__).resolve().parents[1] / "code" / "client.py"
spec = importlib.util.spec_from_file_location("capstone_client", client_path)
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)

validate_readings = client.validate_readings
prepare_batch_frame = client.prepare_batch_frame
prepare_csv_payload = client.prepare_csv_payload
predict_local = client.predict_local
submit_batch_transform = client.submit_batch_transform


RAW_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


class FakeEncoder:
    def transform(self, frame):
        mapping = {"H": [1, 0], "L": [0, 1], "M": [0, 0]}
        return np.array([mapping[value] for value in frame.iloc[:, 0]])

    def get_feature_names_out(self, columns):
        return np.array(["Type_H", "Type_L"])


class FakeModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.tile([0.7, 0.3], (len(frame), 1))


class FakeS3:
    def __init__(self):
        self.put_args = None
        self.get_args = None

    def put_object(self, **kwargs):
        self.put_args = kwargs

    def get_object(self, **kwargs):
        self.get_args = kwargs
        return {"Body": io.BytesIO(b"1,0.30\n0,0.10\n")}


class FakeSageMaker:
    def describe_transform_job(self, **kwargs):
        return {
            "TransformJobStatus": "Completed",
            "TransformOutput": {
                "S3OutputPath": "s3://output-bucket/results/run-1/"
            },
        }


class FakeTransformer:
    def __init__(self):
        self.latest_transform_job = type("Job", (), {"name": "job-1"})()
        self.call = None

    def transform(self, **kwargs):
        self.call = kwargs


def valid_reading():
    return {
        "Type": "L",
        "Air temperature [K]": "296.2",
        "Process temperature [K]": 306.9,
        "Rotational speed [rpm]": 1526,
        "Torque [Nm]": 34.9,
        "Tool wear [min]": 140,
    }


class TestClient(unittest.TestCase):
    def test_validate_readings_casts_and_preserves_feature_order(self):
        cleaned = validate_readings(valid_reading(), RAW_FEATURES)
        self.assertEqual(list(cleaned), RAW_FEATURES)
        self.assertEqual(cleaned["Air temperature [K]"], 296.2)

    def test_validate_readings_rejects_missing_extra_and_invalid_values(self):
        reading = valid_reading()
        del reading["Torque [Nm]"]
        with self.assertRaises(ValueError):
            validate_readings(reading, RAW_FEATURES)

        reading = valid_reading()
        reading["Unexpected"] = 1
        with self.assertRaises(ValueError):
            validate_readings(reading, RAW_FEATURES)

        reading = valid_reading()
        reading["Type"] = "X"
        with self.assertRaises(ValueError):
            validate_readings(reading, RAW_FEATURES)

        reading = valid_reading()
        reading["Torque [Nm]"] = "not-a-number"
        with self.assertRaises(ValueError):
            validate_readings(reading, RAW_FEATURES)

        reading = valid_reading()
        reading["Torque [Nm]"] = float("inf")
        with self.assertRaises(ValueError):
            validate_readings(reading, RAW_FEATURES)

    def test_prepare_batch_frame_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            prepare_batch_frame([], RAW_FEATURES)

    def test_prepare_csv_payload_has_no_header(self):
        payload = prepare_csv_payload([valid_reading()], RAW_FEATURES)
        self.assertTrue(payload.startswith("L,296.2,306.9,1526.0,34.9,140.0"))
        self.assertNotIn("Air temperature", payload)

    def test_predict_local_uses_saved_threshold(self):
        bundle = {
            "model": FakeModel(),
            "encoder": FakeEncoder(),
            "numeric_features": RAW_FEATURES[1:],
            "raw_input_features": RAW_FEATURES,
            "feature_order": ["Type_H", "Type_L"] + RAW_FEATURES[1:],
            "threshold": 0.25,
            "model_version": "1.0",
        }
        result = predict_local(valid_reading(), bundle)
        self.assertEqual(result["prediction"], 1)
        self.assertAlmostEqual(result["failure_score"], 0.3)
        self.assertEqual(result["model_version"], "1.0")

    def test_submit_batch_transform_reads_exact_output_and_validates_shape(self):
        readings = [valid_reading(), valid_reading()]
        s3 = FakeS3()
        transformer = FakeTransformer()

        result = submit_batch_transform(
            readings_list=readings,
            transformer=transformer,
            s3_client=s3,
            sagemaker_client=FakeSageMaker(),
            bucket="input-bucket",
            input_key="batch-input/test.csv",
            model_version="1.0",
            raw_input_features=RAW_FEATURES,
        )

        self.assertEqual(s3.put_args["Bucket"], "input-bucket")
        self.assertEqual(s3.put_args["ContentType"], "text/csv")
        self.assertEqual(transformer.call["content_type"], "text/csv")
        self.assertEqual(
            s3.get_args["Key"],
            "results/run-1/test.csv.out",
        )
        self.assertEqual(result["prediction"].tolist(), [1, 0])
        self.assertEqual(result["model_version"].tolist(), ["1.0", "1.0"])


if __name__ == "__main__":
    unittest.main()
