
import unittest
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import io

# Load inference.py
inference_path = (
    Path(__file__).resolve().parents[1]
    / "code"
    / "inference.py"
)

spec = importlib.util.spec_from_file_location(
    "inference", inference_path
)

inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)


class FakeEncoder:

    def transform(self, data):
        mapping = {
            "H": [1, 0],
            "L": [0, 1],
            "M": [0, 0]
        }

        return np.array([
            mapping[value]
            for value in data.iloc[:, 0]
        ])

    def get_feature_names_out(self, columns):
        return np.array(["Type_H", "Type_L"])


class FakeModel:

    classes_ = np.array([0, 1])

    def predict_proba(self, data):
        return np.tile(
            [0.7, 0.3],
            (len(data), 1)
        )


class TestInference(unittest.TestCase):

    def setUp(self):

        self.raw_features = [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        self.bundle = {
            "model": FakeModel(),
            "encoder": FakeEncoder(),
            "numeric_features": self.raw_features[1:],
            "raw_input_features": self.raw_features,
            "feature_order": [
                "Type_H",
                "Type_L"
            ] + self.raw_features[1:],
            "threshold": 0.25
        }

    def test_csv_input(self):

        data = "L,296.2,306.9,1526,34.9,140"

        result = inference.input_fn(
            data,
            "text/csv"
        )

        self.assertEqual(result.shape, (1, 6))

    def test_unsupported_input(self):

        with self.assertRaises(ValueError):
            inference.input_fn(
                "{}",
                "application/json"
            )

    def test_prediction(self):

        data = pd.DataFrame([[
            "L", 296.2, 306.9, 1526, 34.9, 140
        ]])

        result = inference.predict_fn(
            data,
            self.bundle
        )

        self.assertEqual(result.shape, (1, 2))
        self.assertEqual(result[0, 0], 1)
        self.assertAlmostEqual(result[0, 1], 0.3)

    def test_csv_output(self):

        prediction = np.array([[1, 0.3]])

        body, content_type = inference.output_fn(
            prediction,
            "text/csv"
        )

        self.assertEqual(content_type, "text/csv")

        result = pd.read_csv(
            io.StringIO(body),
            header=None
        )

        self.assertEqual(result.shape, (1, 2))
        self.assertAlmostEqual(result.iloc[0, 1], 0.3)


if __name__ == "__main__":
    unittest.main()
