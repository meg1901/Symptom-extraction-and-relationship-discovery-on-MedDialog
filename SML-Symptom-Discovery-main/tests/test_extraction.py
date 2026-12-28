"""Behavior tests for normalization, assertion, and association."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.write_lexicon import main as write_lexicon
from sml.associate import association_table
from sml.extract import analyze_text, symptom_set
from sml.graph import leave_one_out, build_graph
from sml.lexicon import Lexicon
from sml.normalize import normalize


class LexiconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        write_lexicon()
        cls.lexicon = Lexicon.load(ROOT / "data" / "lexicon" / "symptoms.csv")

    def affirmed(self, text: str) -> set[str]:
        _, mentions = analyze_text(text, self.lexicon, 6)
        return symptom_set(mentions, "context")

    def raw(self, text: str) -> set[str]:
        _, mentions = analyze_text(text, self.lexicon, 6)
        return symptom_set(mentions, "lexicon")

    def test_lexicon_has_expected_coverage(self) -> None:
        self.assertGreaterEqual(len(self.lexicon.system), 70)
        self.assertGreater(len(self.lexicon.lookup), len(self.lexicon.system))

    def test_fever_and_cough(self) -> None:
        found = self.affirmed("I have a fever and a dry cough.")
        self.assertEqual(found, {"fever", "cough"})

    def test_negation_stops_at_but(self) -> None:
        found = self.affirmed("I have no fever but I have a cough.")
        self.assertEqual(found, {"cough"})
        self.assertIn("fever", self.raw("I have no fever but I have a cough."))

    def test_denies_coordinates(self) -> None:
        found = self.affirmed("Denies chest pain or shortness of breath.")
        self.assertEqual(found, set())

    def test_pseudo_negation(self) -> None:
        found = self.affirmed("Not only a headache but also a fever.")
        self.assertEqual(found, {"headache", "fever"})

    def test_post_negation(self) -> None:
        self.assertEqual(self.affirmed("Fever is unlikely."), set())

    def test_experiencer(self) -> None:
        found = self.affirmed("My mother has a headache, but I have a cough.")
        self.assertEqual(found, {"cough"})

    def test_historical(self) -> None:
        found = self.affirmed("I have a history of migraines, but today it is a headache.")
        self.assertIn("headache", found)
        self.assertNotIn("migraine", found)

    def test_uncertainty_does_not_erase_a_real_pain(self) -> None:
        found = self.affirmed("The abdominal pain could be from gas.")
        self.assertEqual(found, {"abdominal pain"})

    def test_possible_fever_is_not_affirmed(self) -> None:
        found = self.affirmed("Possible fever, but I definitely have a cough.")
        self.assertEqual(found, {"cough"})

    def test_not_sure_does_not_negate(self) -> None:
        found = self.affirmed("I am not sure about the fever but I have a cough.")
        self.assertIn("cough", found)
        self.assertNotIn("fever", found)

    def test_pain_rewrite_and_negation(self) -> None:
        found = self.affirmed("Pain in my left knee and no chest pain.")
        self.assertEqual(found, {"knee pain"})

    def test_abbreviation_and_blocked_negation_phrase(self) -> None:
        self.assertEqual(
            self.affirmed("SOB since yesterday."),
            {"shortness of breath"},
        )
        self.assertEqual(self.affirmed("I have no sense of smell."), {"loss of smell"})

    def test_cannot_breathe_is_a_symptom_not_a_negation(self) -> None:
        self.assertIn("shortness of breath", self.affirmed("I cannot breathe."))

    def test_hypothetical_does_not_cross_the_period(self) -> None:
        found = self.affirmed("If you develop chest pain, seek care. I have a cough.")
        self.assertIn("cough", found)
        self.assertNotIn("chest pain", found)

    def test_pain_with_filler_words(self) -> None:
        found = self.affirmed("I have pain in the middle of my chest.")
        self.assertEqual(found, {"chest pain"})

    def test_breathing_problem(self) -> None:
        self.assertEqual(self.affirmed("I am suffering from a breathing problem."), {"shortness of breath"})

    def test_normalize_is_idempotent_for_pain(self) -> None:
        once = normalize("Pain in my left knee")
        self.assertEqual(normalize(once), once)
        self.assertIn("knee pain", once)


class AssociationTests(unittest.TestCase):
    def test_npmi_identities(self) -> None:
        units = [{"fever", "cough"}] * 10 + [{"fever"}] * 0
        # Perfect co-occurrence of two symptoms that always appear together.
        table = association_table([{"fever", "cough"}] * 20, min_pair=1)
        row = table.iloc[0]
        self.assertAlmostEqual(row["npmi"], 1.0, places=6)
        self.assertAlmostEqual(row["jaccard"], 1.0, places=6)
        independent = [{"fever"}] * 10 + [{"cough"}] * 10 + [{"fever", "cough"}] * 1
        # 1 co-occurrence, df 11 and 11, N 21 -> not exactly independent.
        exact = [{"a"}] * 9 + [{"b"}] * 9 + [{"a", "b"}] + [set()] * 81
        # ni=10, nj=10, nij=1, N=100
        exact = [{"a"}] * 9 + [{"b"}] * 9 + [{"a", "b"}] + [set()] * 81
        table = association_table(exact, min_pair=1)
        self.assertAlmostEqual(float(table.iloc[0]["npmi"]), 0.0, places=6)
        self.assertAlmostEqual(float(table.iloc[0]["lift"]), 1.0, places=6)
        del units, independent

    def test_expansion_recovers_a_tight_group(self) -> None:
        units = [{"cough", "fever", "sore throat"}] * 30 + [{"knee pain"}] * 30
        table = association_table(units, min_pair=1)
        graph = build_graph(
            table,
            ["cough", "fever", "sore throat", "knee pain"],
            min_cooccur=5,
            npmi_min=0.05,
            p_value_max=0.05,
        )
        groups = {"uri": ["cough", "fever", "sore throat", "knee pain"]}
        # knee pain is not associated; put the real group alone so LOO is meaningful
        groups = {"uri": ["cough", "fever", "sore throat"]}
        frame, chance, trials = leave_one_out(
            table[table["n_ij"] >= 5],
            groups,
            ["cough", "fever", "sore throat", "knee pain"],
            graph,
            [1, 2],
        )
        npmi_rows = frame[frame["method"] == "npmi"]
        self.assertEqual(trials, 3)
        self.assertGreaterEqual(float(npmi_rows["hit@1"].mean()), 0.99)
        self.assertGreater(chance[1], 0)


if __name__ == "__main__":
    unittest.main()
