"""Synthetic images, stubbed environment and HTTP client. No external requests."""
import base64
import copy
import io
import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image

if __package__:
    from . import vision_review as v
    from .answer_review import review
    from .test_answer_review import specimen
else:
    import vision_review as v
    from answer_review import review
    from test_answer_review import specimen


def response(answer):
    fragment = dict(type='output_text', text=json.dumps(answer))
    msg = dict(type='message', role='assistant', content=[fragment])
    return json.dumps(dict(status='completed', output=[dict(type='reasoning'), msg])).encode()


class TestShadow(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((768, 1024), dtype='uint16')
        self.frame[384, 512] = 65535
        self.centers = [(512, 384)]
        self.options = dict(send=True, model='gpt-test')
        env = patch.object(v.os, 'environ', {'OPENAI_API_KEY':'fixture', 'SEM_API_KEY':'excluded'})
        self.env = env.start()
        self.addCleanup(env.stop)
        worker = patch.object(v.subprocess, 'run')
        self.mock = worker.start()
        self.addCleanup(worker.stop)
        self.mock.return_value = SimpleNamespace(returncode=0, stdout=response({'choice':'A'}))

    def test_preview_all_tasks(self):
        with patch.object(v.os, 'environ', None):
            for q in range(1,10):
                r = v.shadow(q, self.frame, self.centers)
                self.assertEqual(r['status'], 'preview')
                self.assertFalse(r['submit'])
                self.assertIsNone(r['choice'])
        self.mock.assert_not_called()

    def test_scope_and_crops(self):
        r = v.shadow(4, self.frame, self.centers + [(250,260)], **self.options)
        self.assertEqual((r['choice'], r['candidates']), ('A', ['A','B']))
        kw = self.mock.call_args.kwargs
        self.assertEqual(kw['env'], {'OPENAI_API_KEY': 'fixture'})
        self.assertLessEqual(kw['timeout'], 2)
        self.assertNotIn(b'fixture', kw['input'])
        args = json.loads(kw['input'])
        self.assertFalse(args['store'])
        self.assertEqual(args['text']['format']['schema']['properties']['choice']['enum'],
                         ['A', 'B', 'hold', 'recapture'])
        image = args['input'][0]['content'][2]
        data = base64.b64decode(image['image_url'].split(',')[1])
        with Image.open(io.BytesIO(data)) as crop:
            self.assertEqual(crop.size, (256, 256))
            self.assertEqual(crop.getpixel((128, 128)), 255)
            self.assertFalse(crop.info)

    def test_local_veto(self):
        q,s,r,o = specimen(4)
        for accepted in (False, True):
            o['full_width_break'] = accepted
            observation = dict(review=review(q,s,r,o), intent=dict(q=q))
            saved = copy.deepcopy(observation)
            item = v.shadow(q,self.frame,self.centers,observation=observation,**self.options)
            self.assertEqual(item['choice'], 'A')
            self.assertEqual(item['local_review_passed'], accepted)
            self.assertEqual(saved, observation)
            self.assertFalse(item['submit'])
            self.assertNotIn('candidate_SI',item)

    def test_only_known_outputs(self):
        for choice in ['hold','recapture']:
            self.mock.return_value.stdout = response({'choice':choice})
            self.assertEqual(v.shadow(9,self.frame,self.centers,**self.options)['choice'],choice)
        for raw in [b'invalid', b'{"status":"incomplete"}', response({'choice':'B'}),
                    response({'choice':'A','submit':True}), response({'choice':'0.195'})]:
            self.mock.return_value.stdout = raw
            item = v.shadow(4, self.frame, self.centers, **self.options)
            self.assertEqual(item['status'], 'invalid_response')
            self.assertIsNone(item['choice'])

    def test_no_key_timeout_and_failure(self):
        def check(status):
            r = v.shadow(4, self.frame, self.centers, **self.options)
            self.assertEqual(r['status'],status)
            self.assertIsNone(r['choice'])
            self.assertFalse(r['submit'])
        with patch.object(v.os,'environ',{'SEM_API_KEY':'excluded'}):
            check('missing_key')
        self.mock.assert_not_called()
        self.mock.return_value.returncode = 1
        check('unavailable')
        self.mock.side_effect = subprocess.TimeoutExpired('mock',.01)
        check('timeout')
        self.assertEqual(self.mock.call_count,2)

    def test_invalid_before_network(self):
        for args in [dict(send=True),dict(send=True, model='https://other'),
                     dict(timeout=float('nan')),dict(send=1)]:
            with self.assertRaises(ValueError):
                v.shadow(5,self.frame,self.centers,**args)
        for centers in [[],self.centers*4,[(3,5)],[(False,3)]]:
            with self.assertRaises(ValueError):
                v.shadow(8,self.frame,centers,**self.options)
        self.mock.assert_not_called()

    def test_worker_uses_fixed_endpoint(self):
        with patch('http.client.HTTPSConnection') as ctor, patch.object(v.sys,'stdin') as inp, \
                patch.object(v.sys,'stdout') as out:
            inp.buffer.read.return_value = b'{}'
            conn = ctor.return_value
            reply = conn.getresponse.return_value
            reply.status = 200
            reply.read.return_value = b'ok'
            self.assertEqual(v._worker(),0)
            self.assertEqual(ctor.call_args.args[0],'api.openai.com')
            self.assertEqual(conn.request.call_args.args[:3],('POST','/v1/responses', b'{}'))
            out.buffer.write.assert_called_once_with(b'ok')
            conn.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
