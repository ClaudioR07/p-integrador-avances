from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
import torch

from features.resnet50_extractor import ResNet50Extractor
from preprocessing.to_image import render_png
from utils.seed import set_seed


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("configs/sesion02_principal.json").read_text())
        set_seed(cls.config["seed"],torch_enabled=True)
        torch.set_num_threads(cls.config["resnet"]["num_threads"])
        cls.extractor = ResNet50Extractor(cls.config["resnet"])

    def test_frozen_eval_and_real_embedding_dimensions(self):
        self.assertFalse(self.extractor.model.training)
        self.assertTrue(all(not p.requires_grad for p in self.extractor.model.parameters()))
        # Solo fixture unitaria; no representa una medición ni se usa en experimentos.
        signal = [(.001 if 800<i<1200 else .0001) for i in range(2001)]
        png = render_png(signal,[0.,.002],self.config["image"])
        values = self.extractor._infer([png])
        self.assertEqual(values.shape,(1,2048))
        self.assertTrue(np.isfinite(values).all())

    def test_missing_weights_never_download(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = dict(self.config["resnet"],checkpoint_path=str(Path(folder)/"missing-11ad3fa6.pth"))
            with self.assertRaises(FileNotFoundError):
                ResNet50Extractor(cfg)

    def test_imagenet_normalization_white_rgb(self):
        from PIL import Image
        value = self.extractor.transform(Image.new("RGB",(224,224),(255,255,255)))
        self.assertEqual(tuple(value.shape),(3,224,224))
        expected = torch.tensor([(1-.485)/.229,(1-.456)/.224,(1-.406)/.225])
        torch.testing.assert_close(value[:,0,0],expected)
