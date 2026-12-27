import unittest
import sys
from types import SimpleNamespace as Obj
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'script'))
from measure_payload_bias import measure, SOURCE, STATES, WRENCH

def records(source='pwm',n=520):
    for i in range(n):
        time = Obj(to_sec=lambda:i/10.)
        if not i:
            yield SOURCE, Obj(data=source), time
        for key in STATES:
            yield key, Obj(data=5), time
        yield WRENCH, Obj(header=Obj(stamp=time,frame_id='assembly_cog'),
                          wrench=Obj(force=Obj(x=0,y=0,z=-4),
                                     torque=Obj(x=-.1,y=.2,z=0))), time

class BiasTest(unittest.TestCase):
    def test_average(self):
        self.assertEqual(measure(records(),10)[0],[.4,-.1,.2])
    def test_reject_source(self):
        with self.assertRaises(ValueError):
            measure(records('pc_spinal'),10)
    def test_short(self):
        with self.assertRaises(ValueError):
            measure(records(n=400),10)

if __name__=='__main__':
    unittest.main()
