import unittest
from itertools import permutations
from pathlib import Path
from unittest.mock import MagicMock, patch

from inference.reward_model import rank


class RewardInputTests(unittest.TestCase):
    def test_candidate_order(self):
        base = Path("examples")
        titles = ["Warm light", "Reading lamp", "Touch controls", "Adjustable arm"]
        candidates = [
            {"image": f"photos/{i}.png", "title": title}
            for i, title in enumerate(titles)
        ]
        for count in (2, 3, 4):
            with self.subTest(count=count):
                row = {"id": "lamp", "candidates": candidates[:count]}
                paths, prompt = rank.prepare_record(row, base)
                self.assertEqual(paths, [base / f"photos/{i}.png" for i in range(count)])
                for label, title in zip("ABCD", titles[:count]):
                    self.assertIn(f'图{label}的标题是"{title}"', prompt)
                self.assertIn(">".join("ABCD"[:count]), prompt)

    def test_candidate_image_root(self):
        row = {"candidates": [
            {"image": "first/ad.jpg", "title": "Warm light"},
            {"image": "second/ad.jpg", "title": "Reading lamp"},
        ]}
        paths, _ = rank.prepare_record(row, Path("examples"), Path("assets"))
        self.assertEqual(paths, [Path("assets/first/ad.jpg"), Path("assets/second/ad.jpg")])

    def test_conversation_uses_the_question_only(self):
        row = {
            "image": ["source/one.png", "source/two.png"],
            "conversations": [
                {"from": "human", "value": "<image>\n<image>\nRank the two ads."},
                {"from": "gpt", "value": "B>A"},
            ],
            "true_ctr_list": [0.1, 0.2],
        }
        paths, prompt = rank.prepare_record(row, Path("examples"), Path("assets"))
        self.assertEqual(paths, [Path("assets/one.png"), Path("assets/two.png")])
        self.assertEqual(prompt, "Rank the two ads.")

    def test_invalid_records(self):
        ad = {"image": "one.png", "title": "Warm light"}
        for row in (
            {},
            {"candidates": [ad]},
            {"candidates": [ad] * 5},
            {"candidates": [ad, {"image": "two.png", "title": "  "}]},
            {"candidates": [ad, {"title": "Reading lamp"}]},
            {"image": ["one.png", "two.png"], "conversations": []},
            {"image": ["one.png", "two.png"], "conversations": [{"from": "gpt", "value": "B>A"}]},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                rank.prepare_record(row, Path("examples"))


class RankingTests(unittest.TestCase):
    def test_rewards_follow_input_order(self):
        for labels in ("AB", "ABC", "ABCD"):
            for order in permutations(labels):
                with self.subTest(order=order):
                    ranking, rewards = rank.parse_ranking(" > ".join(order), len(labels))
                    self.assertEqual(ranking, ">".join(order))
                    self.assertEqual(len(rewards), len(labels))
                    for label, reward in zip(labels, rewards):
                        self.assertAlmostEqual(reward, 1 - order.index(label) / len(labels))

    def test_invalid_rankings(self):
        for text in ("", "A", "A>B", "A>A>C", "A>B>D", "A>B>C>D", "ABC", "A>>B>C"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                rank.parse_ranking(text, 3)

    @patch.dict("sys.modules", torch=MagicMock())
    @patch.object(rank, "make_inputs")
    def test_decode_generated_tokens(self, make_inputs):
        row = {
            "id": "lamp",
            "image": ["one.png", "two.png"],
            "conversations": [{"from": "human", "value": "Rank the two ads."}],
        }
        model, processor = MagicMock(), MagicMock()
        inputs = {"input_ids": MagicMock(shape=(1, 12))}
        make_inputs.return_value.to.return_value = inputs
        processor.batch_decode.return_value = ["B>A"]

        result = rank.rank_record(model, processor, row, Path("examples"))

        model.generate.assert_called_once_with(
            **inputs, max_new_tokens=128, do_sample=False, num_beams=1
        )
        generated = model.generate.return_value
        generated.__getitem__.assert_called_once_with((slice(None), slice(12, None)))
        self.assertIs(processor.batch_decode.call_args.args[0], generated.__getitem__.return_value)
        self.assertEqual(result, {"id": "lamp", "ranking": "B>A", "rewards": [0.5, 1.0]})


if __name__ == "__main__":
    unittest.main()
