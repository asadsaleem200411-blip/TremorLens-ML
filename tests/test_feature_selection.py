import unittest

from ml.model_pipeline import get_features


class TestGetFeatures(unittest.TestCase):
    def test_each_experiment_returns_expected_features_in_order(self):
        expected = {
            "A": (
                ["geo_x", "geo_y", "geo_z", "magnitude"],
                ["mag_type"],
            ),
            "AB": (
                ["geo_x", "geo_y", "geo_z", "magnitude",
                 "nst", "gap", "dmin", "rms_model"],
                ["mag_type"],
            ),
            "ABC": (
                ["geo_x", "geo_y", "geo_z", "magnitude",
                 "nst", "gap", "dmin", "rms_model",
                 "horizontalError", "magError", "magNst"],
                ["mag_type", "locationSource", "magSource"],
            ),
            "ABCD": (
                ["geo_x", "geo_y", "geo_z", "magnitude",
                 "nst", "gap", "dmin", "rms_model",
                 "horizontalError", "magError", "magNst",
                 "event_year"],
                ["mag_type", "locationSource", "magSource", "net"],
            ),
        }

        for experiment, expected_features in expected.items():
            with self.subTest(experiment=experiment):
                self.assertEqual(get_features(experiment), expected_features)


if __name__ == "__main__":
    unittest.main()
