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
                       q, f'第{q}题', f'Ｑ０{q}', f'Q#{q}', f'Question {q}', f'#{q}')

    def test_paraphrases(self):
        self.check(1, '大颗粒在哪？', 'Where is the largest loose particle?')
        self.check(2, '样品上的大颗粒有多大？', 'Find the diameter of the loose particle.')
        self.check(3, '金电极上的裂缝中点', 'Middle of the fissure on a gold contact pad?')
        self.check(4, '第四题，M4开路', 'Locate the complete break in the fourth metal layer.')
        self.check(5, '找出跨接两根M3导线的颗粒', 'Which metal particle bridges two wires?')
        self.check(6, '超透镜里露出基底的方块中心', 'Where are the film and pillars both missing?')
        self.check(7, '量未刻蚀方块边长', 'Side length of a flat film square with no pillars?')
        self.check(8, '定位梳齿之间的微粒', 'Find the tiny particle between comb fingers.')
        self.check(9, '第九题，纳米柱侧壁和竖直方向夹角', 'What is the taper of the nanopillars?')

    def test_conflicts(self):
        self.check(None, 'Q1/Q2', '第六题和第七题', 'Q4/5', 'Q8 or hunt-cone-angle',
                   'Q1 大颗粒直径', '第4题 M3短路', 'hunt-particle-size 大颗粒中心在哪？',
                   'M4开路和M3短路', '大颗粒的中心和直径', 'Q10 M4断路', 'hunt-fake-particle-size')
        self.assertEqual(resolve('第八题 Q4')['reason'], 'conflict')
        self.assertEqual(resolve('大颗粒的中心和直径')['candidates'], [1, 2])
        self.check(4, 'Q4 try-hunt-track-crack M4断路')

    def test_distractors_and_no_text_passthrough(self):
        self.check(None, True, 0, {}, None, '', '4.5', 'M4', 'metalens', 'MEMS', 'particle',
                   'Where is the dust?', 'M4 short circuit', 'M3开路', 'sample stage tilt angle',
                   '请提高倍率并调焦', '没有纳米柱', '请看这张图', 'Q12', 'a' * 9000)
        payload = "__import__('os').system('untrusted')"
        self.check(None, payload)
        self.assertNotIn('untrusted', json.dumps(resolve('Q4 ' + payload)))


if __name__ == '__main__':
    unittest.main()
