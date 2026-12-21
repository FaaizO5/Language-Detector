"""Unit and Streamlit integration checks. Run with unittest discover."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from predict import MAX_CHARACTERS, detect_language, load_model, wordnet_available
from preprocessing import ROOT, demonstrate, prepare_text
from train_model import LABELS, dataset_fingerprint, load_dataset, split_dataset


class PreprocessingTests(unittest.TestCase):
    def test_cleans_and_normalizes_both_scripts(self):
        self.assertEqual(prepare_text("<b>HELLO!</b> https://example.com 123 كيا؟"), "hello کیا")
        self.assertEqual(prepare_text(" \u200c \tکِتابِیں  اور 🙂 "), "کِتابِیں اور")

    def test_visualizer_stages_keep_normalized_tokens(self):
        sample = demonstrate("The dogs are running.")
        self.assertEqual(sample["tokens"], ["the", "dogs", "are", "running"])
        self.assertEqual(sample["stems"], ["the", "dog", "are", "run"])
        if "stopwords" not in sample["missing"]:
            self.assertEqual(sample["filtered"], ["dogs", "running"])
        if "wordnet" not in sample["missing"]:
            self.assertEqual(sample["lemmas"], ["the", "dog", "are", "running"])

    def test_urdu_stopwords_and_morphology_scope(self):
        sample = demonstrate("یہ کتاب ہے۔")
        self.assertEqual(sample["filtered"], ["کتاب"])
        self.assertIsNone(sample["stems"])
        self.assertIsNone(sample["lemmas"])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_balanced_and_disjoint_split(self):
        dataset = load_dataset()
        train, test = split_dataset(dataset)
        self.assertEqual(dataset["language"].value_counts().to_dict(), dict.fromkeys(LABELS, 1000))
        self.assertEqual(len(train), 1600)
        self.assertEqual(len(test), 400)
        self.assertFalse(set(train["normalized"]) & set(test["normalized"]))
        self.assertEqual(test["language"].value_counts().to_dict(), dict.fromkeys(LABELS, 200))
        self.assertEqual(self.model.dataset_sha256_, dataset_fingerprint())
        self.assertEqual(self.model.training_size_, len(train))

    def test_validation_removes_normalized_duplicates_and_wrong_script(self):
        dataset = load_dataset().groupby("language").head(5)[["text", "language"]]
        duplicate = {"text": dataset.iloc[0]["text"] + "!!!", "language": dataset.iloc[0]["language"]}
        invalid = {"text": "this is English", "language": "Urdu"}
        extras = pd.DataFrame([duplicate, invalid, {"text": " ", "language": "English"}])
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "dataset.csv"
            pd.concat([dataset, extras]).to_csv(csv_path, index=False, encoding="utf-8")
            self.assertEqual(len(load_dataset(csv_path)), 10)

    def test_english_and_urdu_predictions(self):
        samples = [
            ("The neighbors brought extra blankets when the lights went out.", "English"),
            ("ہم سب نے آج ساتھ بیٹھ کر کھانا کھایا۔", "Urdu"),
        ]
        for sentence, expected in samples:
            with self.subTest(language=expected):
                result = detect_language(sentence, self.model)
                self.assertEqual(result.language, expected)
                self.assertEqual(result.character_count, len(sentence))
                self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)

    def test_invalid_and_ambiguous_inputs(self):
        for text in (
            "", "  \n", "123 ٤٥٦", "🦋😃", "#*&!", "OK", "hello دنیا",
            "Aap kya kar rahe hain?", "Bonjour, je voudrais du pain.",
            "Le concert commence at huit heures.", "We're leaving pero quiero quedarme.",
            "こんにちは世界", "https://example.com", "z" * (MAX_CHARACTERS + 1),
        ):
            with self.subTest(text=text[:35]):
                result = detect_language(text, self.model)
                self.assertIsNone(result.language)
                self.assertTrue(result.warning)

    def test_english_sentence_without_function_word_clues(self):
        if not wordnet_available():
            self.skipTest("Install WordNet to test the English vocabulary check.")
        result = detect_language("Distant mountains shimmer beneath pale clouds.", self.model)
        self.assertEqual(result.language, "English")

    def test_long_paragraph(self):
        text = "We read the books after dinner. " * 300
        result = detect_language(text, self.model)
        self.assertEqual(result.language, "English")
        self.assertEqual(result.word_count, 1800)


class AppTests(unittest.TestCase):
    def test_all_pages_and_detector_workflow(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertEqual(app.radio[0].value, "Language Detector")

        app.button[2].click().run()
        self.assertTrue(app.warning)
        app.button[1].click().run()
        app.button[2].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "Urdu")

        app.radio[0].set_value("NLP Visualizer").run()
        self.assertFalse(app.exception)
        app.selectbox[0].set_value("Detector text").run()
        self.assertFalse(app.exception)

        app.radio[0].set_value("Language Detector").run()
        self.assertIn("بارش", app.text_area[0].value)
        app.text_area[0].set_value("We saw the birds near our window.").run()
        self.assertFalse(app.metric)
        app.button[2].click().run()
        self.assertEqual(app.metric[0].value, "English")
        app.button[3].click().run()
        self.assertEqual(app.text_area[0].value, "")
        self.assertFalse(app.metric)

        app.radio[0].set_value("Model Performance").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 4)
        self.assertTrue(app.dataframe)
        self.assertEqual(app.radio[0].options, ["Overview", "Language Detector", "NLP Visualizer", "Model Performance"])


if __name__ == "__main__":
    unittest.main()
