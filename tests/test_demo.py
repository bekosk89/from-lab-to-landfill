import sys,unittest
from pathlib import Path
import numpy as np
import cv2
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from live_demo import Station,draw
from predict import WasteSorter,find_model
from reject_option import decide
from web_demo import qr_png

class Mock:
    classes=np.array(['glass','metal'])
    memory=None
    def __init__(self): self.i=0
    def analyse(self,ims):
        p=np.eye(2)[[self.i%2]]
        self.i+=1
        return dict(proba=p,X=p,why=[''])
    def learn(self,*a): return True

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=WasteSorter(use_memory=False)
    def test_six(self):
        files=sorted((root/'samples').glob('*.jpg'))
        decisions,p=self.model.predict([cv2.imread(str(f)) for f in files])
        self.assertEqual(list(decisions),['paper','food','glass','metal','paper','plastic'])
        self.assertEqual(p.shape,(6,6))
    def test_variants(self):
        for fast,five in [(True,False),(False,True),(True,True)]:
            m=WasteSorter(find_model(fast,five),use_memory=False)
            _,p=m.predict([cv2.imread(str(root/'samples/Glass_10.jpg'))])
            self.assertEqual(p.shape,(1,5 if five else 6))
            self.assertAlmostEqual(p.sum(),1,places=5)
    def test_rejection(self):
        self.assertEqual(decide(np.array([[.9,.1],[.5,.5]]),['glass','metal']).tolist(),[0,-1])
    def test_qr(self):
        self.assertTrue(qr_png('http://127.0.0.1:8000/').startswith(b'\x89PNG'))
    def test_state(self):
        s=Station(alpha=1)
        s.models['accurate']=Mock()
        s.tally={'glass':0,'metal':0,'MANUAL CHECK':0}
        bg=np.zeros((360,640,3),np.uint8)
        s.learn_background(bg)
        for i in range(30): state=s.step(bg+80)
        self.assertEqual(s.tally['MANUAL CHECK'],1)
        self.assertEqual(state['state'],'locked')
        self.assertEqual(draw(bg,state,15,s).shape,(720,1280,3))
        self.assertEqual(s.correct(1),'glass')
        for i in range(10):s.step(bg+80)
        self.assertEqual(s.tally,{'glass':1,'metal':0,'MANUAL CHECK':0})
        self.assertEqual(s.step(bg)['state'],'empty')
        self.assertIsNone(s.correct(1))
if __name__=='__main__': unittest.main()
