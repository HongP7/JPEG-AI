import unittest

from src.model_stats import measure
from src.models import build_model


class ModelStatsTests(unittest.TestCase):
    def test_reports_fp32_model_weight_size_separately_from_checkpoint_file(self) -> None:
        model = build_model(
            {
                "arch": "scale_hyperprior",
                "num_features": 4,
                "latent_channels": 4,
                "hyper_channels": 2,
            }
        )

        stats = measure(model, height=64, width=64)

        expected_mib = round(stats["params_total"] * 4 / (1024 * 1024), 3)
        self.assertEqual(stats["model_weights_mib"], expected_mib)
        self.assertNotIn("checkpoint_file_mib", stats)
        self.assertGreater(stats["encode_macs_per_image"], 0)
        self.assertGreater(stats["decode_macs_per_image"], 0)


if __name__ == "__main__":
    unittest.main()
