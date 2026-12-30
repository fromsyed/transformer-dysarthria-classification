import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from .config import DEFAULT

@keras.utils.register_keras_serializable(package="TORGO")

class Position(layers.Layer):
    def build(self,shape):
        self.pos=self.add_weight(name="pos",shape=(1,shape[1],shape[2]),initializer="random_normal",trainable=True)
    def call(self,x): return x+self.pos[:,:tf.shape(x)[1]]

@keras.utils.register_keras_serializable(package="TORGO")

class KeyMask(layers.Layer):
    def call(self,m): return tf.cast(m[:,None,None,:],tf.float32)

@keras.utils.register_keras_serializable(package="TORGO")

class Pool(layers.Layer):
    def call(self,inputs):
        x,m=inputs; w=tf.cast(m,tf.float32)[:,:,None]
        return tf.reduce_sum(x*w,1)/tf.maximum(tf.reduce_sum(w,1),1)

@keras.utils.register_keras_serializable(package="TORGO")

class SmoothSparseCE(keras.losses.Loss):
    def __init__(self,label_smoothing=0.1,name="smooth_sparse_ce",**kwargs):
        super().__init__(name=name,**kwargs); self.label_smoothing=label_smoothing
    def call(self,y_true,y_pred):
        y=tf.one_hot(tf.cast(tf.reshape(y_true,[-1]),tf.int32),2)
        return keras.losses.categorical_crossentropy(y,y_pred,label_smoothing=self.label_smoothing)
    def get_config(self):
        c=super().get_config(); c.update({"label_smoothing":self.label_smoothing}); return c

def _encoder(x,mask,cfg):
    a=layers.MultiHeadAttention(num_heads=cfg.num_heads,key_dim=cfg.d_model//cfg.num_heads,dropout=cfg.dropout)(x,x,attention_mask=mask)
    x=layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x,layers.Dropout(cfg.dropout)(a)]))
    f=layers.Dense(2*cfg.d_model,activation="gelu")(x); f=layers.Dropout(cfg.dropout)(f); f=layers.Dense(cfg.d_model)(f)
    return layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x,layers.Dropout(cfg.dropout)(f)]))

def build_model(cfg=DEFAULT):
    mel=keras.Input((cfg.max_frames,cfg.n_mels),name="mel")
    valid=keras.Input((cfg.max_frames,),dtype="bool",name="valid")
    x=Position()(layers.Dense(cfg.d_model)(mel)); mask=KeyMask()(valid)
    for _ in range(cfg.num_blocks): x=_encoder(x,mask,cfg)
    x=Pool()([x,valid]); x=layers.Dense(64,activation="gelu")(x); x=layers.Dropout(cfg.dropout)(x)
    model=keras.Model({"mel":mel,"valid":valid},layers.Dense(2,activation="softmax")(x))
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=cfg.learning_rate,weight_decay=.01,clipnorm=1.),
                  loss=SmoothSparseCE(cfg.label_smoothing),metrics=["accuracy"])
    return model
