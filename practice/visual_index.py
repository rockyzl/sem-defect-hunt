"""Local, transparent SEM descriptor. Use for retrieval, not metrology."""
from pathlib import Path
import io
import numpy as np
from PIL import Image


def render(a):
    values = a.astype(float)
    lo, hi = np.percentile(values,[.4,99.95])
    return Image.fromarray(np.uint8(np.clip((values-lo)*244 / max(hi-lo,1),0,255)))


def encode(image):
    # On a 128 x 96 grid use 16 x 12 blocks. Keep structure and two edge directions.
    a = np.asarray(image.convert('L').resize((128,96),Image.Resampling.BOX),dtype=np.float64)
    def describe(x):
        z=x.reshape(12,8,16,8).mean(axis=(1,3)).ravel()
        z=z-z.mean()
        return z/max(np.linalg.norm(z),1.e-9)
    vector = np.concatenate([describe(a), describe(np.abs(np.diff(a,axis=1,prepend=a[:,:1]))),
                               describe(np.abs(np.diff(a,axis=0,prepend=a[:1,:])))])
    return (vector/max(np.linalg.norm(vector),1.e-9)).astype('float32')


def retrieve(matrix, ids, query, exclude, k=3):
    if len(matrix) != len(ids):
        raise ValueError('Expect one ID per image')
    similarities = matrix @ query
    # Suppress the query run, not just the current frame. Keep one result per run.
    records = {}
    for tag,score in zip(ids,similarities):
        if tag != exclude:
            records[tag]=max(float(score),records.get(tag,-np.inf))
    return sorted(records.items(),key=lambda i: -i[1])[:k]
