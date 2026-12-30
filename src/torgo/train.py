import argparse, json
from pathlib import Path
import numpy as np
from .config import DEFAULT
from .data import index_recordings, extract_mel, speaker_split, spec_augment

def load_arrays(rows):
    xs,ms,keep=[],[],[]
    for r in rows:
        try: x,m,_=extract_mel(r["path"])
        except Exception: continue
        xs.append(x); ms.append(m); keep.append(r)
    return np.stack(xs),np.stack(ms),keep

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-root",required=True)
    ap.add_argument("--epochs",type=int,default=DEFAULT.epochs)
    ap.add_argument("--out",default="model/best_transformer_tuned.keras"); a=ap.parse_args()
    import tensorflow as tf
    from sklearn.metrics import f1_score
    from sklearn.utils.class_weight import compute_class_weight
    from .model import build_model
    rows=index_recordings(a.data_root); assert rows,"No array-mic WAVs found"
    X,M,rows=load_arrays(rows); y=np.array([r["label"] for r in rows],np.int32)
    groups=speaker_split(rows,DEFAULT.seed)
    idx={k:np.flatnonzero([r["speaker"] in v for r in rows]) for k,v in groups.items()}
    rng=np.random.default_rng(DEFAULT.seed)
    Xtr=np.stack([spec_augment(x,m,rng) for x,m in zip(X[idx["train"]],M[idx["train"]])])
    def ds(Xa,Ma,ya,shuffle=False):
        d=tf.data.Dataset.from_tensor_slices(({"mel":Xa,"valid":Ma},ya))
        return (d.shuffle(2048,seed=DEFAULT.seed) if shuffle else d).batch(DEFAULT.batch_size).prefetch(tf.data.AUTOTUNE)
    train=ds(Xtr,M[idx["train"]],y[idx["train"]],True); val=ds(X[idx["val"]],M[idx["val"]],y[idx["val"]])
    class ValF1(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            p=self.model.predict(val,verbose=0).argmax(1)
            logs["val_macro_f1"]=f1_score(y[idx["val"]],p,average="macro",zero_division=0)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    weights=dict(enumerate(compute_class_weight("balanced",classes=np.array([0,1]),y=y[idx["train"]])))
    model=build_model()
    model.fit(train,validation_data=val,epochs=a.epochs,class_weight=weights,callbacks=[
        ValF1(),tf.keras.callbacks.ModelCheckpoint(a.out,monitor="val_macro_f1",mode="max",save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_macro_f1",mode="max",patience=8),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",patience=3,factor=.5)])
    print(json.dumps({k:groups[k] for k in groups},indent=2))
if __name__=="__main__": main()
