"""Native SEM1 stream integrity and fallback tests."""
import json
import struct
import unittest
from unittest.mock import Mock

import numpy as np

if __package__:
    from . import scan_stream as stream
else:
    import scan_stream as stream


def change(msg, **fields):
    n, = struct.unpack_from('<I', msg, 4)
    h = json.loads(msg[8:8+n])
    h.update(fields)
    header = json.dumps(h).encode()
    return b'SEM1' + struct.pack('<I',len(header)) + header + msg[8+n:]


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = np.arange(768*1024,dtype=np.uint16).reshape(768,1024)
        cls.settings = dict(mag=500,hfw=.000254,pixel=2.48046875e-7,dwell=1e-6,
            hv=15000,landing=15000,focus=.0112,spot=3,detector='etd',srot=0,
            bsX=0,bsY=0,stageX=0,stageY=0,wd=.01,tilt=0,rot=0,contrast=50,
            brightness=0,capture=False,tv=False)
        cls.expected = dict(frame=1,settings=cls.settings,after=1.,through=2.,end_not_before=2.)
        cls.chunks = list(stream._mock_chunks(cls.a,1,cls.settings,1.,2.))

    def test_native_no_fetch(self):
        fallback = Mock()
        result = stream.frame_or_fetch(iter(self.chunks),fallback,**self.expected)
        fallback.assert_not_called()
        self.assertEqual(result.dtype, np.uint16)
        self.assertFalse(result.flags.writeable)
        np.testing.assert_array_equal(result,self.a)
        self.assertEqual(int(result[0,257]),257)

    def test_partial_order_and_duplicate(self):
        c=self.chunks
        for chunks in ([],c[:-1],c[1:],c[:4]+c[5:],c[:4]+c[3:],
                       [c[1],c[0]]+c[2:],c+[c[0]]):
            self.assertIsNone(stream.assemble_frame(chunks, **self.expected))

    def test_settings_integrity(self):
        for fields in (dict(mag=600),dict(stigX=.2),dict(capture=0),dict(res=2),
                       dict(stageX=1.e-12),dict(detector='inlens'),dict(dwell=float('nan'))):
            c=self.chunks.copy()
            c[5]=change(c[5],settings=dict(self.settings,**fields))
            self.assertIsNone(stream.assemble_frame(c, **self.expected))
        for expected in ({},dict(self.settings,mag=501)):
            self.assertIsNone(stream.assemble_frame(self.chunks,
                **dict(self.expected,settings=expected)))

    def test_stale_and_invalid_metadata(self):
        for fields in (dict(frame=2),dict(frame=True),dict(row0=-1),dict(rows=0),
                       dict(width=256),dict(col0=2),dict(rows=769),dict(rows=28),
                       dict(fw=2048),dict(fh=1536),dict(step=2),dict(bits=8),
                       dict(depth=8),dict(t=1.),dict(t=1.01),dict(t=2.5),
                       dict(t=float('nan')),dict(t=True)):
            c=self.chunks.copy()
            c[4]=change(c[4],**fields)
            self.assertIsNone(stream.assemble_frame(c, **self.expected))
        for args in (dict(after=1.1),dict(through=2.2,end_not_before=2.1),
                     dict(through=1.9),dict(frame=False),dict(after=float('nan'))):
            self.assertIsNone(stream.assemble_frame(self.chunks,**dict(self.expected,**args)))

    def test_malformed_fallback(self):
        msg=self.chunks[0]
        for part in (None,'text',b'',b'SEM1',b'SEM1'+b'\xff'*6,b'BAD!'+msg[4:],
                     msg[:-1],msg+b'!',msg[:8]+b'\xff'+msg[9:]):
            get=Mock(return_value=self.a)
            recovered=stream.frame_or_fetch([part]+self.chunks[1:],get,**self.expected)
            get.assert_called_once_with()
            self.assertIs(recovered,self.a)

    def test_interrupted_stream(self):
        def interrupted():
            yield self.chunks[0]
            raise TimeoutError
        self.assertIsNone(stream.assemble_frame(interrupted(),**self.expected))


if __name__=='__main__':
    unittest.main()
