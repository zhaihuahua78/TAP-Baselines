"""Transductive ZLaP, text classifiers. See LICENSE and ../SOURCES.md."""
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import cg


@torch.no_grad()
def predict(images, text, k=5, gamma=5, alpha=0.3):
    # Separate inner-product neighbours for images (including self) and text.
    # Bound GPU memory even for the 30,300-image Food101 test set.
    n, c = len(images), len(text)
    cols, weights = [], []
    for batch in images.split(512):
        v, i = (batch @ images.T).topk(min(k, n))
        u, j = (batch @ text.T).topk(min(k, c))
        cols.append(torch.cat((i+c, j), 1).cpu().numpy())
        weights.append(torch.cat((v.clamp_min(0), u.clamp_min(0)**gamma), 1).cpu().numpy())
    col = np.vstack(cols)
    row = np.repeat(np.arange(c, n+c), col.shape[1])
    graph = sparse.csr_matrix((np.vstack(weights).ravel(), (row, col.ravel())), shape=(n+c, n+c))
    graph = graph + graph.T
    graph.setdiag(0)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    degree[degree == 0] = 1
    scale = sparse.diags(degree**-0.5)
    lap = sparse.eye(n+c, format='csr') - alpha * (scale @ graph @ scale)
    scores = np.empty((n, c))
    for label in range(c):
        y = np.zeros(n+c)
        y[label] = 1
        try:
            z, status = cg(lap, y, rtol=1e-6, maxiter=50)
        except TypeError:  # SciPy < 1.12
            z, status = cg(lap, y, tol=1e-6, maxiter=50)
        if status or not np.isfinite(z).all():
            raise RuntimeError(f'ZLaP solver failed for class {label}, status {status}')
        scores[:, label] = z[c:]
    return scores.argmax(1)
