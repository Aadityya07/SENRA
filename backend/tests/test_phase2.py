import unittest
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from app.context.state_tracker import EmotionalTrend
from app.decision.decision_engine import CompanionDecisionEngine
from app.fusion.fusion_engine import EmotionFusionEngine, ModalityReading
from app.safety.safety_layer import RiskAssessment
from app.storage.database import Database


def distribution(key):
    return {name: float(name == key) for name in ("joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral")}


class Phase2PolicyTests(unittest.TestCase):
    def test_new_user_memory_requires_opt_in(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "senra.db"
            # Simulate an existing Phase 1 database whose column default is 1.
            old = sqlite3.connect(path)
            old.execute("CREATE TABLE users (user_id TEXT PRIMARY KEY, memory_enabled INTEGER NOT NULL DEFAULT 1, preferences TEXT NOT NULL DEFAULT '{}', created_at REAL NOT NULL)")
            old.commit(); old.close()
            db = Database(path)
            self.assertFalse(db.ensure_user("new_user")["memory_enabled"])
            db.set_memory_enabled("new_user", True)
            self.assertTrue(db.ensure_user("new_user")["memory_enabled"])
            db._conn.close()

    def test_smile_cannot_override_distressed_words(self):
        text = ModalityReading("text", "sad", distribution("sadness"), -0.8, 0.4, 0.7, 0.8)
        face = ModalityReading("face", "smile", {**{k: 0.0 for k in distribution("joy")}, "neutral": 0.7, "joy": 0.3}, 0.12, 0.35, 0.25, 0.35)
        fused = EmotionFusionEngine().fuse([text, face])
        self.assertEqual(fused.emotion, "sad")
        self.assertEqual(fused.dominant, "sadness")
        self.assertLess(fused.confidence, text.confidence)

    def test_short_emotional_share_stays_short(self):
        fused = EmotionFusionEngine().fuse([ModalityReading("text", "sad", distribution("sadness"), -0.7, 0.3, 0.8, 0.8)])
        trend = EmotionalTrend("new", -0.7, 0.3, 0, 0, 1)
        decision = CompanionDecisionEngine().decide("My presentation went badly.", fused, trend, RiskAssessment(), 1)
        self.assertEqual(decision.length, "brief")
        self.assertFalse(any("End with one" in item for item in decision.guidance))


if __name__ == "__main__":
    unittest.main()
