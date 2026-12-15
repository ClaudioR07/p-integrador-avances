import json
import struct
import unittest
from pathlib import Path

from preprocessing.to_image import fit_y_bounds, render_png


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("configs/config.yaml").read_text())["image"]

    def test_png_dimensions_rgb_determinism_and_no_metadata(self):
        signal = [.001]*2001
        a = render_png(signal,[0.,.002],self.config)
        self.assertEqual(a,render_png(signal,[0.,.002],self.config))
        self.assertEqual(a[:8],b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II",a[16:24]),(224,224))
        self.assertEqual(a[25],2)  # RGB sin paleta ni transparencia.
        cursor, chunks = 8, []
        while cursor<len(a):
            size = struct.unpack(">I",a[cursor:cursor+4])[0]
            chunks.append(a[cursor+4:cursor+8])
            cursor += size+12
        self.assertEqual(chunks,[b"IHDR",b"IDAT",b"IEND"])

    def test_y_bounds_fit_only_supplied_train(self):
        train,validation = [[.001]*2001],[[.009]*2001]
        bounds = fit_y_bounds(train)
        self.assertEqual(bounds,[0.,.001])
        render_png(validation[0],bounds,self.config)
        self.assertEqual(bounds,[0.,.001])

    def test_amplitude_is_preserved_with_fixed_bounds(self):
        a = render_png([.001]*2001,[0.,.002],self.config)
        b = render_png([.002]*2001,[0.,.002],self.config)
        self.assertNotEqual(a,b)

    def test_renderer_accepts_no_label_or_path(self):
        import inspect
        self.assertEqual(list(inspect.signature(render_png).parameters),["signal","y_bounds","config"])
