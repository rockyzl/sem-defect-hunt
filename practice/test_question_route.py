"""Offline regression tests for task identification. No evidence ZIP needed."""
import json
from pathlib import Path
import unittest

if __package__:
    from .question_route import resolve, SLUGS, TITLES
else:
    from question_route import resolve, SLUGS, TITLES


class QuestionRoute(unittest.TestCase):
    def check(self, expected, *questions):
        for question in questions:
            with self.subTest(question=question):
                result = resolve(question)
                self.assertEqual(result['q'], expected, result)
                if expected is not None:
                    self.assertEqual(result['candidates'], [expected])

    def test_task_cards_and_official_identifiers(self):
        cards = json.loads(Path(__file__).with_name('task_cards.json').read_text(encoding='utf-8'))
        self.assertEqual(len(cards), 9)
        for c, slug, title in zip(cards, SLUGS, TITLES):
            q = c['n']
            self.assertIn(slug, c['terms'])
            self.check(q, c['title'], c['question'], slug, 'try-hunt-' + slug, 'hunt-' + slug,
                       title, 'Practice (0 points) · ' + title, 'SEM Defect Hunt · ' + title,
                       q, f'question #{q}', f'Q0{q}', f'Q#{q}', f'Question {q}', f'#{q}')

    def test_paraphrases(self):
        self.check(1, 'Where is the large particle?', 'Where is the largest loose particle?')
        self.check(2, 'How big is the large particle on the sample?', 'Find the diameter of the loose particle.')
        self.check(3, 'Midpoint of a crack in the gold electrode', 'Middle of the fissure on a gold contact pad?')
        self.check(4, 'Q4, open circuit in M4', 'Locate the complete break in the fourth metal layer.')
        self.check(5, 'Find the particle bridging two M3 traces', 'Which metal particle bridges two wires?')
        self.check(6, 'Center of the square of bare substrate in a metalens', 'Where are the film and pillars both missing?')
        self.check(7, 'Measure the side length of the unetched square', 'Side length of a flat film square with no pillars?')
        self.check(8, 'Locate the speck between comb electrodes', 'Find the tiny particle between comb fingers.')
        self.check(9, 'Question 9, nanopillar sidewall angle from vertical', 'What is the taper of the nanopillars?')

    def test_english_examples_and_holdout(self):
        for filename in ('question_examples.json', 'question_holdout.json'):
            samples = json.loads(Path(__file__).with_name(filename).read_text(encoding='utf-8'))
            for sample in samples:
                self.check(sample['expected'], sample['text'])

    def test_uncertain_film(self):
        result = resolve('I am unsure whether film remains on the square of the metalens.')
        self.assertIsNone(result['q'])
        self.assertEqual(result['candidates'], [6, 7])

    def test_conflicts(self):
        self.check(None, 'Q1/Q2', 'Question 6 and Question 7', 'Q4/5', 'Q8 or hunt-cone-angle',
                   'Q1 large particle diameter', 'Q4 M3 short', 'hunt-particle-size Where is the center of the large particle?',
                   'M4 open circuit and M3 short', 'Large particle center and diameter', 'Q10 M4 break', 'hunt-fake-particle-size')
        self.assertEqual(resolve('Question 8 Q4')['reason'], 'conflict')
        self.assertEqual(resolve('Large particle center and diameter')['candidates'], [1, 2])
        self.check(4, 'Q4 try-hunt-track-crack M4 break')

    def test_distractors_and_no_text_passthrough(self):
        self.check(None, True, 0, {}, None, '', '4.5', 'M4', 'metalens', 'MEMS', 'particle',
                   'Where is the dust?', 'M4 short circuit', 'M3 open circuit', 'sample stage tilt angle',
                   'Increase magnification and focus', 'No nanopillars', 'Look at this image', 'Q12', 'a' * 9000)
        payload = "__import__('os').system('untrusted')"
        self.check(None, payload)
        self.assertNotIn('untrusted', json.dumps(resolve('Q4 ' + payload)))


if __name__ == '__main__':
    unittest.main()
