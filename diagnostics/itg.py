"""Frozen linear probes for interventional transfer gap."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract_representations(encoder, loader, device):
    encoder.eval()
    xs, ys = [], []
    with torch.no_grad():
        for batch in loader:
            out = encoder(batch[0].to(device))
            xs.append((out[0] if isinstance(out, (tuple, list)) else out).cpu().numpy())
            ys.append(torch.as_tensor(batch[-2]).cpu().numpy())
    if not xs:
        raise ValueError("Empty probe loader")
    return np.concatenate(xs), np.concatenate(ys)


def invariance_to_spurious_correlation(encoder, train_loader, environments,
                                      test_loader_uncorr=None, device=torch.device("cpu"),
                                      C=1.0, seed=0, max_iter=3000, waterbirds=False):
    """Fit a standardized train-only probe. ITG = 100*(acc_corr-acc_interv)/acc_corr.

    For Waterbirds, corr and interv are majority and minority subsets of the
    same test split, defined by label equal to background and unequal to it.
    """
    if not isinstance(environments, dict):
        environments = {"corr": environments, "interv": test_loader_uncorr}
    was_training = encoder.training
    encoder.to(device).eval()
    try:
        x, y = extract_representations(encoder, train_loader, device)
        probe = make_pipeline(StandardScaler(), LogisticRegression(
            C=C, max_iter=max_iter, random_state=seed)).fit(x, y)
        result = {"n_probe_train": len(y), "rep_dim": x.shape[1], "C": C, "seed": seed,
                  "probe_iters": int(probe[-1].n_iter_.max())}
        if waterbirds:
            from data.waterbirds import group_metrics
            loader = environments["test"]
            xt, yt = extract_representations(encoder, loader, device)
            groups = np.concatenate([torch.as_tensor(b[-1]).numpy() for b in loader])
            pred = probe.predict(xt)
            same = yt == groups
            gm = group_metrics(yt, pred, groups)
            result.update(acc_avg=float(np.mean(pred == yt)),
                          acc_worst_group=gm["worst_group"],
                          acc_corr=float(np.mean(pred[same] == yt[same])),
                          acc_interv=float(np.mean(pred[~same] == yt[~same])))
        else:
            for name, loader in environments.items():
                xt, yt = extract_representations(encoder, loader, device)
                result["acc_" + name] = float(probe.score(xt, yt))
                result["n_" + name] = len(yt)
        result["itg_drop"] = 100 * (result["acc_corr"] - result["acc_interv"]) / max(result["acc_corr"], 1e-8)
        result["accuracy_drop"] = result["itg_drop"]
        return result
    finally:
        encoder.train(was_training)
