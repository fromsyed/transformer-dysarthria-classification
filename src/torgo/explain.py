import numpy as np

def integrated_gradients(model,mel,mask,target=None,steps=32):
    import tensorflow as tf
    mel=np.asarray(mel,np.float32); baseline=np.zeros_like(mel)
    if target is None:
        target=int(model.predict({"mel":mel[None],"valid":mask[None]},verbose=0).argmax(1)[0])
    grads=[]
    for alpha in np.linspace(0,1,steps):
        x=tf.Variable((baseline+alpha*(mel-baseline))[None])
        with tf.GradientTape() as tape:
            out=model({"mel":x,"valid":tf.constant(mask[None])},training=False)[:,target]
        grads.append(tape.gradient(out,x).numpy()[0])
    return (mel-baseline)*np.mean(grads,axis=0)
