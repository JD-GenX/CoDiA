import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inference.merged_dm import check_env, make_input, prepare

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_verified_sources(self):
        for name, digest in prepare.SOURCE_HASHES.items():
            with self.subTest(name=name):
                self.assertEqual(prepare.sha(ROOT / name), digest)
        self.assertEqual(
            prepare.sha(ROOT / "Z-image-train/transformer_z_image.py"), check_env.TRANSFORMER
        )

    def test_environment_pins(self):
        requirements = (ROOT / "requirements.txt").read_text().splitlines()
        reference = (ROOT / "inference/merged_dm/versions.txt").read_text().splitlines()
        for name, version in check_env.EXPECTED.items():
            self.assertIn(f"{name}=={version}", requirements)
        for line in requirements:
            if "==" in line and not line.startswith("#"):
                self.assertIn(line, reference)


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.image = self.root / "input.png"
        self.image.touch()
        self.data = self.root / "single.json"

    @patch.object(make_input, "image_size", return_value=(32, 48))
    def test_single_image(self, size):
        record = make_input.make_record(self.image, "  商品  ")
        size.assert_called_once_with(self.image)
        prepare.write(self.data, [record])
        rows, hashes = prepare.resolve_sample(self.data, None)
        self.assertEqual(rows[0]["sku_title_cn"], "商品")
        self.assertEqual(rows[0]["f_path"], str(self.image))
        self.assertEqual(set(hashes), {"f_path", "f_path_trans", "f_path_siglip", "f_ocr_path"})
        self.assertEqual(set(hashes.values()), {prepare.sha(self.image)})

    @patch.object(make_input, "image_size", side_effect=[(32, 48), (64, 96)])
    def test_reference_and_relocation(self, size):
        reference = self.root / "reference.png"
        reference.touch()
        record = make_input.make_record(self.image, "商品", reference)
        record["f_path"] = "old/location/reference.png"
        prepare.write(self.data, [record])
        rows, _ = prepare.resolve_sample(self.data, self.root)
        self.assertEqual(rows[0]["f_path"], str(reference))
        self.assertEqual(rows[0]["f_path_trans"], str(self.image))
        self.assertEqual((rows[0]["width"], rows[0]["height"]), (64, 96))

    def test_reject_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            make_input.make_record(self.image, "  ")
        for rows in ([], [{}, {}], [{}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                prepare.write(self.data, rows)
                prepare.resolve_sample(self.data, None)


if __name__ == "__main__":
    unittest.main()
