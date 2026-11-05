import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.context.state_tracker import EmotionalTrend
from app.decision.decision_engine import CompanionDecisionEngine
from app.fusion.fusion_engine import EmotionFusionEngine, ModalityReading
from app.orchestration.prompt_orchestrator import PromptOrchestrator
from app.perception.text_emotion import TextEmotionResult, apply_sarcasm
from app.pipeline import CompanionPipeline
from app.response.humanizer import humanize, strip_trailing_offer
from app.safety.safety_layer import RiskAssessment
from app.storage.database import Database
from app.voice.tts import prosody, speech_text


def dist(key):
    return {k: float(k == key) for k in ("joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral")}


def positive(label="joy"):
    return TextEmotionResult("text", label, dist("joy"), 0.7, 0.5, 0.6, 0.8)


class InterruptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "t.db")
        self.pipe = CompanionPipeline.__new__(CompanionPipeline)
        self.pipe.db = self.db
        self.cid = self.db.create_conversation("u_test", "t")

    def tearDown(self):
        self.db._conn.close()
        self.tmp.cleanup()

    def test_keeps_only_what_was_heard(self):
        self.db.add_message(self.cid, "user", "tell me about it", {})
        self.db.add_message(self.cid, "assistant", "First sentence. Second sentence that was never played.", {"turn_id": "t1"})
        history = self.db.get_messages(self.cid)
        note, msg = self.pipe._apply_interruption(history, {"turn_id": "t1", "heard": "First sentence."}, "wait, no")
        stored = self.db.get_messages(self.cid)[-1]
        self.assertEqual(stored["content"], "First sentence. —")
        self.assertTrue(stored["meta"]["interrupted"])
        self.assertIn("First sentence.", note)
        self.assertEqual(msg, "wait, no")

    def test_nothing_heard_folds_turn_into_next(self):
        self.db.add_message(self.cid, "user", "I was thinking about", {})
        self.db.add_message(self.cid, "assistant", "partial", {"turn_id": "t2", "stopped": True})
        history = self.db.get_messages(self.cid)
        note, msg = self.pipe._apply_interruption(history, {"turn_id": "t2", "heard": ""}, "my exams next week")
        self.assertIsNone(note)
        self.assertEqual(msg, "I was thinking about my exams next week")
        self.assertEqual(self.db.get_messages(self.cid), [])
        self.assertEqual(history, [])

    def test_no_interruption_is_a_no_op(self):
        self.assertEqual(self.pipe._apply_interruption([], None, "hi"), (None, "hi"))


class SarcasmTests(unittest.TestCase):
    def test_shouted_praise_is_negative(self):
        res = apply_sarcasm(positive(), "Yeah, everything is just GREAT.", None)
        self.assertLess(res.valence, 0)
        self.assertIn("sarcasm", res.cues)

    def test_mild_phrase_needs_negative_context(self):
        self.assertGreater(apply_sarcasm(positive(), "oh great, it worked", None).valence, 0)
        self.assertLess(apply_sarcasm(positive(), "oh great, it broke again", -0.5).valence, 0)

    def test_genuine_joy_untouched(self):
        self.assertGreater(apply_sarcasm(positive(), "This is great, thank you!", None).valence, 0)


class HumanizerTests(unittest.TestCase):
    def test_invented_name_removed_when_unknown(self):
        self.assertEqual(humanize("That's really kind of you to say, Maya! I'm glad."), "That's really kind of you to say! I'm glad.")

    def test_known_name_kept(self):
        self.assertIn("Aditya", humanize("Good to see you, Aditya. How was it?", "Aditya"))

    def test_stock_opener_removed_but_never_empties(self):
        self.assertEqual(humanize("Absolutely! Sci-fi is a great escape."), "Sci-fi is a great escape.")
        self.assertEqual(humanize("That's amazing!"), "That's amazing!")

    def test_trailing_offer_removed(self):
        text = "It adjusts its weights from feedback. Does that make sense? Would you like me to elaborate?"
        self.assertEqual(strip_trailing_offer(text), "It adjusts its weights from feedback.")


class VoiceTests(unittest.TestCase):
    def test_speech_text_drops_markdown(self):
        out = speech_text("## Steps\n- **First**, open [the docs](https://x.y)\n```py\nprint(1)\n```")
        self.assertNotIn("*", out)
        self.assertNotIn("#", out)
        self.assertNotIn("https", out)
        self.assertIn("the docs", out)

    def test_prosody_is_subtle(self):
        rate, pitch, volume = prosody({"rate": 0.5, "pitch": -1, "energy": 0})
        self.assertEqual((rate, pitch, volume), ("-12%", "-4Hz", "-8%"))
        self.assertEqual(prosody(None), ("+0%", "+0Hz", "+0%"))

    def test_spoken_mode_prompting(self):
        fused = EmotionFusionEngine().fuse([ModalityReading("text", "curious", dist("neutral"), 0.1, 0.4, 0.3, 0.7)])
        trend = EmotionalTrend("new", 0.1, 0.4, 0, 0, 1)
        decision = CompanionDecisionEngine().decide("Explain how neural networks learn.", fused, trend, RiskAssessment(), 1)
        p = PromptOrchestrator().build("Explain how neural networks learn.", [], fused, trend, RiskAssessment(), decision,
                                       "", "neutral_black", spoken=True)
        self.assertIn("spoken aloud", p.messages[-1]["content"])
        self.assertNotIn("| RAM |", p.messages[-1]["content"])
        self.assertEqual(p.structured_context["response_channel"], "voice")
        self.assertIn("Never address them by any name", p.briefing)


if __name__ == "__main__":
    unittest.main()
