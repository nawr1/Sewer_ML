import numpy as np
from sklearn.metrics import precision_score, recall_score, sk_fbeta_score

CIW_WEIGHTS = {
    "VA": 0.0310,
    "RB": 1.0000,
    "OB": 0.5518,
    "PF": 0.2896,
    "DE": 0.1622,
    "FS": 0.6419,
    "IS": 0.1847,
    "RO": 0.3559,
    "IN": 0.3131,
    "AF": 0.0811,
    "BE": 0.2275,
    "FO": 0.2477,
    "GR": 0.0901,
    "PH": 0.4167,
    "PB": 0.4167,
    "OS": 0.9009,
    "OP": 0.3829,
    "OK": 0.4396,
}

def precision_recall(y_true, y_pred, eps = 1e-8):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision = precision_score(y_true, y_pred, zero_division = 0)
    recall = recall_score(y_true, y_pred, zero_division = 0)
    return precision, recall

def per_class_precision_recall(y_true, y_pred, class_names):
    results = {}
    for i, name in enumerate(class_names):
        p, r = precision_recall(y_true[:, i], y_pred[:, i])
        results[name] = {"precision": p, "recall": r}
        return results
    
def fbeta_score(y_true, y_pred, beta = 2.0, eps = 1e-8):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return fbeta_score(y_true, y_pred, beta = beta, zero_division = 0)

def per_class_fbeta(y_true, y_pred, class_names, beta = 2.0):
    scores = {}
    for i, name in enumerate(class_names):
        scores[name] = fbeta_score(y_true[:, i], y_pred[:, i], beta = beta)
        return scores
    
def f2_ciw(y_true, y_pred, class_names, ciw_weights = CIW_WEIGHTS):
    per_class = per_class_fbeta(y_true, y_pred, class_names, beta = 2.0)
    numerator = 0
    denominator = 0
    for name, f2 in per_class.items:
        if name in ciw_weights:
            w = ciw_weights[name]
            numerator += f2 * w
            denominator += w
    
    if denominator == 0:
        raise ValueError("No class names in CIW_WEIGHTS")
    return numerator / denominator, per_class

def f1_normal(is_normal_true, is_normal_pred):
    return fbeta_score(is_normal_true, is_normal_pred, beta = 1.0)

def evaluate_predictions(y_true, y_pred, class_names, threshold = 0.5, y_scores = None):
    if y_scores is not None:
        y_pred = (y_scores >= threshold).astype(int)
 
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
 
    score_f2ciw, per_class = f2_ciw(y_true, y_pred, class_names)
    per_class_pr = per_class_precision_recall(y_true, y_pred, class_names)
 
    normal_true = (y_true.sum(axis=1) == 0).astype(int)
    normal_pred = (y_pred.sum(axis=1) == 0).astype(int)
    score_f1normal = f1_normal(normal_true, normal_pred)
 
    return {
        "F2_CIW": score_f2ciw,
        "F1_Normal": score_f1normal,
        "per_class_F2": per_class,
        "per_class_precision_recall": per_class_pr,
    }

# if __name__ == "__main__":
#     rng = np.random.default_rng(0)
#     names = list(CIW_WEIGHTS.keys())
#     y_true = rng.integers(0, 2, size=(200, len(names)))
#     y_scores = rng.random(size=(200, len(names)))
 
#     results = evaluate_predictions(y_true, None, names, threshold=0.5, y_scores=y_scores)
#     print("F2_CIW:", round(results["F2_CIW"] * 100, 2))
#     print("F1_Normal:", round(results["F1_Normal"] * 100, 2))