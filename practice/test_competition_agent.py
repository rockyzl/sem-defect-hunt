import unittest
if __package__:
    from .competition_agent import CompetitionAgent, budget, worthwhile
    from .test_formal_rehearsal import example
    from .test_method_router import image, scan
else:
    from competition_agent import CompetitionAgent, budget, worthwhile
    from test_formal_rehearsal import example
    from test_method_router import image, scan


class Competitor(unittest.TestCase):
    def setUp(self):
        self.state = scan()
        self.state['readouts']['scan']['frame'] = 2
        self.state['run'] = dict(time_used=12, actions_used=3, attempts_used=0, timing='wall')
        self.agent = CompetitionAgent(example())
        self.agent.bind('hunt-particle-size','a')

    def test_terminal(self):
        s = self.state['run']
        self.assertEqual(budget(s)['spare_writes'],146)
        self.assertEqual(budget(dict(s, time_used=590))['action'], 'final_review_only')
        self.assertEqual(budget(dict(s, actions_used=149))['action'], 'final_review_only')
        for bad in (dict(time_used=600),dict(actions_used=150),dict(timing='simulated'),
                    dict(attempts_used=1),dict(time_used=float('nan'))):
            self.assertEqual(budget(dict(s, **bad))['action'],'stop')
        s['attempts_used'] = 1
        self.assertEqual(self.agent.observe('a',None,self.state,fresh=True)['action'],'stop')
        s['attempts_used'] = 0
        self.assertEqual(self.agent.observe('a',None,self.state,fresh=True)['action'],'stop')

    def test_context(self):
        p = self.agent
        with self.assertRaises(ValueError):
            p.bind(p.cid,'b')
        def run(key='a',fresh=True):
            return p.observe(key,image(),self.state,fresh=fresh)
        self.assertEqual(run('b')['action'],'stop')
        self.assertEqual(run(fresh=False)['action'],'stop')
        self.state['controls']['stageX'] = 1e-6
        self.assertEqual(run()['action'],'stop')
        self.state['controls']['stageX'] = 0
        first = run()
        self.assertEqual(first['intent']['q'],2)
        self.assertFalse(first['submit'])
        self.assertIsNone(first['candidate_SI'])
        self.assertEqual(run()['action'],'stop')
        self.state['readouts']['scan']['frame'] += 2
        self.state['run']['time_used'] = 5
        self.assertEqual(run()['action'],'stop')

    def test_scan_proposal_requires_schema(self):
        self.assertEqual(self.agent.opening('a',self.state,dict(controls=[]))['action'],'stop')
        self.state['run']['actions_used'] = 149
        self.assertEqual(self.agent.opening('a',self.state,dict(controls=[]))['action'],'final_review_only')

    def test_value_of_observation(self):
        self.assertFalse(worthwhile((.9,.2),(.9,.2),10))
        self.assertTrue(worthwhile((.9,.2),(.9,.1),10))
        self.assertTrue(worthwhile((.9,.2),(.95,.2),10))
        with self.assertRaises(ValueError):
            worthwhile((1.5,0),(1,0),0)
