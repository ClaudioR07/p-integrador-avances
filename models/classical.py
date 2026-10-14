"""Candidatos modestos; escalado de SVM ajustado por cada train/fold."""
def make_candidates(config, seed):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    candidates = {}
    for c in config["svm_C"]:
        candidates[f"svm_C{c:g}"] = Pipeline([
            ("scale", StandardScaler()),
            ("classifier", SVC(C=c, kernel=config["svm_kernel"], gamma=config["svm_gamma"], random_state=seed))])
    for depth in config["rf_max_depth"]:
        candidates[f"rf_depth{depth}"] = RandomForestClassifier(
            n_estimators=config["rf_n_estimators"], max_depth=depth,
            random_state=seed,n_jobs=config["n_jobs"])
    return candidates
