import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from onnx_inference import load_class_names, normalize_scores, preprocess_image


class OnnxInferenceTests(unittest.TestCase):
    def test_preprocess_resizes_and_center_crops_to_nchw(self):
        image = Image.new("RGB", (400, 200), color=(255, 64, 0))

        tensor = preprocess_image(image, [1, 3, 224, 224])

        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_allclose(tensor[0, :, 112, 112], [1.0, 64 / 255, 0.0])

    def test_probability_scores_are_preserved(self):
        scores = normalize_scores(np.array([[0.2, 0.8]], dtype=np.float32))

        np.testing.assert_allclose(scores, [0.2, 0.8])

    def test_logits_are_converted_to_probabilities(self):
        scores = normalize_scores(np.array([[0.0, 1.0]], dtype=np.float32))

        self.assertAlmostEqual(float(scores.sum()), 1.0)
        self.assertGreater(float(scores[1]), float(scores[0]))

    def test_class_names_load_from_export_sidecar(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            names_path = Path(temp_dir) / "best.classes.json"
            names_path.write_text(json.dumps(["Healthy_Leaf", "Bacterial_Leaf_Spot"]), encoding="utf-8")

            self.assertEqual(load_class_names(names_path), ["Healthy_Leaf", "Bacterial_Leaf_Spot"])


if __name__ == "__main__":
    unittest.main()
