"""Fourier ring correlation, used by gatta80R_metrics.py."""
import numpy as np
PIX, BLOCK = 5.0, 500

def frc_resolution(df, extent):
    x0, y0, size = extent
    nb = int(size / PIX)
    half = (df.frame.to_numpy() // BLOCK) % 2
    imgs = [np.histogram2d(df.x[half == h], df.y[half == h], bins=nb,
                           range=[[x0, x0 + size], [y0, y0 + size]])[0] for h in (0, 1)]
    F1, F2 = (np.fft.fftshift(np.fft.fft2(i)) for i in imgs)
    yy, xx = np.indices(F1.shape) - nb // 2
    r = np.hypot(xx, yy).astype(int).ravel()
    num = np.bincount(r, np.real(F1 * np.conj(F2)).ravel())
    den = np.sqrt(np.bincount(r, (np.abs(F1) ** 2).ravel()) * np.bincount(r, (np.abs(F2) ** 2).ravel()))
    frc = (num / np.maximum(den, 1e-12))[: nb // 2]
    frc = np.convolve(frc, np.ones(5) / 5, mode="same")
    q = np.arange(len(frc)) / (nb * PIX)
    below = np.where((frc < 1 / 7) & (np.arange(len(frc)) > 3))[0]
    return (1 / q[below[0]] if len(below) else np.nan), q, frc
