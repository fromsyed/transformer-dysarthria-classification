import numpy as np, pytest
from src.torgo.data import speaker_split, spec_augment, SPEAKER_RE

def test_speaker_regex():
    assert SPEAKER_RE.search("wav_arraymic/F01/session.wav").group(1)=="F01"
    assert SPEAKER_RE.search("wav_arraymic/FC03/session.wav").group(1)=="FC03"

def test_split_no_overlap():
    rows=[{"speaker":s,"label":l} for s,l in
          [("M01",1),("M02",1),("M03",1),("M04",1),("M05",1),
           ("MC01",0),("MC02",0),("MC03",0),("MC04",0),("MC05",0)]]
    g=speaker_split(rows); alls=sum(g.values(),[])
    assert len(alls)==len(set(alls))==10

def test_spec_augment_shape():
    x=np.ones((251,80),np.float32); out=spec_augment(x,np.ones(251,bool),np.random.default_rng(0))
    assert out.shape==x.shape and out.sum()<=x.sum()

def test_model_builds():
    tf=pytest.importorskip("tensorflow")
    from src.torgo.model import build_model
    m=build_model(); out=m({"mel":np.zeros((2,251,80),np.float32),"valid":np.ones((2,251),bool)})
    assert out.shape==(2,2)
