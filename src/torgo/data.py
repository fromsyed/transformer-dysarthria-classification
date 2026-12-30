import hashlib, re
from pathlib import Path
import numpy as np
from .config import DEFAULT
SPEAKER_RE=re.compile(r"(?<![A-Za-z0-9])([MF]C?\d{2})(?![A-Za-z0-9])",re.I)

def index_recordings(root, mic="wav_arraymic"):
    rows=[]
    for p in sorted(Path(root).rglob("*.wav")):
        if mic not in str(p).lower(): continue
        m=SPEAKER_RE.search(str(p))
        if m:
            s=m.group(1).upper(); rows.append({"path":str(p),"speaker":s,"label":int("C" not in s)})
    return rows

def extract_mel(path,cfg=DEFAULT):
    import librosa
    a,_=librosa.load(path,sr=cfg.sample_rate,mono=True,duration=cfg.max_seconds)
    if len(a)<400 or not np.isfinite(a).all() or np.max(np.abs(a))<1e-7:
        raise ValueError("Invalid or silent audio")
    digest=hashlib.sha256(a.tobytes()).hexdigest()
    a=a/np.max(np.abs(a))
    z=librosa.power_to_db(librosa.feature.melspectrogram(
        y=a,sr=cfg.sample_rate,n_fft=400,hop_length=cfg.hop_length,n_mels=cfg.n_mels),ref=np.max).T/80.0
    k=min(cfg.max_frames,len(z)); x=np.zeros((cfg.max_frames,cfg.n_mels),np.float32); x[:k]=z[:k]
    return x,np.arange(cfg.max_frames)<k,digest

def speaker_split(rows,seed=42):
    rng=np.random.default_rng(seed); groups={"train":[],"val":[],"test":[]}
    for label in (0,1):
        ids=sorted({r["speaker"] for r in rows if r["label"]==label})
        if len(ids)<3: raise ValueError("Need 3+ speakers per class")
        ids=list(rng.permutation(ids)); n=max(1,round(.2*len(ids)))
        groups["test"]+=ids[:n]; groups["val"]+=ids[n:2*n]; groups["train"]+=ids[2*n:]
    assert len(set(sum(groups.values(),[])))==sum(map(len,groups.values()))
    return groups

def spec_augment(x,mask,rng=None,time_masks=2,freq_masks=2,max_time=25,max_freq=12):
    rng=rng or np.random.default_rng(); out=x.copy(); T,F=out.shape
    for _ in range(time_masks):
        w=int(rng.integers(0,max_time+1)); s=int(rng.integers(0,max(1,T-w))); out[s:s+w]=0
    for _ in range(freq_masks):
        w=int(rng.integers(0,max_freq+1)); s=int(rng.integers(0,max(1,F-w))); out[:,s:s+w]=0
    return out
