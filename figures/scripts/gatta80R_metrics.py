import sys
import numpy as np
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from gatta80R_frc import frc_resolution

WIN = 250

def one_off(x, y, frame):
    xy = np.c_[x, y]; w = np.asarray(frame) // WIN
    nb = NearestNeighbors(radius=20).fit(xy).radius_neighbors(xy, return_distance=False)
    rec = np.array([len(np.unique(w[a])) for a in nb])
    return float(np.mean(rec <= 2)), rec

def pair_density(x, y, rmax=300, dr=5):
    t = cKDTree(np.c_[x, y]); r = np.arange(0, rmax + dr, dr)
    c = t.count_neighbors(t, r).astype(float)
    return 0.5 * (r[1:] + r[:-1]), np.diff(c) / (np.pi * (r[1:] ** 2 - r[:-1] ** 2))

def ruler_contrast(x, y):
    rc, g = pair_density(x, y)
    return float(g[(rc > 70) & (rc < 90)].mean() / g[(rc > 40) & (rc < 55)].mean())

def frc(df, ext):
    return frc_resolution(df, ext)
