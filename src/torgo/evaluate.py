import numpy as np

def metrics(truth,pred,prob):
    from sklearn.metrics import balanced_accuracy_score,f1_score,roc_auc_score
    return {"accuracy":float(np.mean(np.asarray(truth)==np.asarray(pred))),
            "balanced_accuracy":float(balanced_accuracy_score(truth,pred)),
            "macro_f1":float(f1_score(truth,pred,average="macro",zero_division=0)),
            "roc_auc":float(roc_auc_score(truth,prob))}
