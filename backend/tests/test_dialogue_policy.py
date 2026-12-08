import unittest
from app.decision.dialogue_policy import adapt_dialogue
from app.decision.decision_engine import CompanionDecision
from app.response.humanizer import humanize


def decision():
    return CompanionDecision('conversation', 'converse', 'emotional', 'brief', 'warm', 'attentive', 'warm', {}, 'none', 'neutral_black', {})


class DialoguePolicyTests(unittest.TestCase):
    def test_short_request_can_require_depth_even_in_voice(self):
        d = decision()
        adapt_dialogue('Explain this in detail', [], d, True)
        self.assertEqual(d.length, 'detailed')

    def test_explicit_brevity_wins(self):
        d = decision()
        adapt_dialogue('Explain in detail, but keep it short', [], d, False)
        self.assertEqual(d.length, 'brief')

    def test_question_streak_breaks_without_deleting_generated_questions(self):
        h = [{'role': 'assistant', 'content': x} for x in ['What happened?', 'How did that feel?']]
        policy = adapt_dialogue('I felt ignored.', h, decision(), False)
        self.assertEqual(policy['questions'], 'avoid')

    def test_user_can_request_listening(self):
        d = decision()
        p = adapt_dialogue('No advice, just listen. No questions.', [], d, False)
        self.assertEqual(p['questions'], 'avoid')
        self.assertTrue(any('give no exercises' in x for x in d.guidance))

    def test_safety_can_still_ask_necessary_question(self):
        d = decision()
        d.priority = 'safety'
        self.assertEqual(adapt_dialogue('No questions', [], d, False)['questions'], 'needed_for_safety')

    def test_humanizer_preserves_grammar_and_uncertainty(self):
        text = 'It sounds like something is weighing on you.'
        self.assertEqual(humanize(text), text)
