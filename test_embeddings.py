"""Integration tests using the real model weights and repository fixture."""

import base64
import math
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import app


class EmbeddingTests(unittest.TestCase):
    def test_image_and_mixed_requests(self):
        image = Path(__file__).with_name("test.jpg")
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        with TestClient(app) as client:
            for payload in ({"image_path": str(image)}, {"image_base64": encoded}):
                with self.subTest(source=next(iter(payload))):
                    mixed = client.post("/embed", json={"texts": ["hello"], **payload})
                    self.assertEqual(mixed.status_code, 200, mixed.text)
                    text, vision = mixed.json()["embeddings"]
                    self.assertEqual(len(text), 384)
                    self.assertEqual(len(vision), 512)

                    single = client.post("/embed/image", json=payload)
                    self.assertEqual(single.status_code, 200, single.text)
                    vector = single.json()["embedding"]
                    self.assertEqual(len(vector), 512)
                    for values in (text, vision, vector):
                        self.assertTrue(all(map(math.isfinite, values)))
