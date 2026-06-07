
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

N_GRID = 201
T = np.linspace(0.0, 1.0, N_GRID)
ETA0 = np.exp(-4.5)


def load_finam(path):
    df = pd.read_csv(path, sep=';')
    df.columns = [c.strip('<>').lower() for c in df.columns]
    df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
    return df[['date', 'open', 'high', 'low', 'close']].sort_values('date').reset_index(drop=True)


def triangular_fuzzy(o, h, l, c):
    o, h, l, c = (np.asarray(v, dtype=float) for v in (o, h, l, c))
    center = np.log(c / o)
    left0  = np.log(l / o)
    right0 = np.log(h / o)
    L = left0[:, None]  + (center - left0)[:, None]  * T[None, :]
    R = right0[:, None] + (center - right0)[:, None] * T[None, :]
    return L, R, center


def gaussian_fuzzy(c, c_prev, h, l):
    a = (c - c_prev) / c_prev
    sigma = (h - l) / (2.0 * c_prev)
    rad = np.sqrt(-2.0 * np.log(np.clip(T, ETA0, 1.0)))
    L = a[:, None] - sigma[:, None] * rad[None, :]
    R = a[:, None] + sigma[:, None] * rad[None, :]
    return L, R, a


def d2_rows(L1, R1, L2, R2):
    return np.trapezoid((L1 - L2) ** 2, T, axis=1) + np.trapezoid((R1 - R2) ** 2, T, axis=1)


def _integral_sum(a, b):
    return np.trapezoid(a * b, T, axis=1).sum()


def _functional(Xl, Xr, Yl, Yr, beta, cross):
    if not cross:
        a1 = (Yl - beta * Xl).mean(axis=0)
        a2 = (Yr - beta * Xr).mean(axis=0)
        resL = Yl - beta * Xl - a1
        resR = Yr - beta * Xr - a2
    else:
        a1 = (Yl - beta * Xr).mean(axis=0)
        a2 = (Yr - beta * Xl).mean(axis=0)
        resL = Yl - beta * Xr - a1
        resR = Yr - beta * Xl - a2
    F = np.trapezoid(resL ** 2, T, axis=1).sum() + np.trapezoid(resR ** 2, T, axis=1).sum()
    return F, a1, a2


def fls_beta(Xl, Xr, Yl, Yr):
    v1 = Xl - Xl.mean(axis=0); v2 = Xr - Xr.mean(axis=0)
    w1 = Yl - Yl.mean(axis=0); w2 = Yr - Yr.mean(axis=0)
    B1 = _integral_sum(v1, v1); B2 = _integral_sum(v2, v2)
    A1p = _integral_sum(w1, v1); A2p = _integral_sum(w2, v2)
    beta_p = max(0.0, (A1p + A2p) / (B1 + B2))
    Fp, a1p, a2p = _functional(Xl, Xr, Yl, Yr, beta_p, cross=False)
    A1n = _integral_sum(w1, v2); A2n = _integral_sum(w2, v1)
    beta_n = min(0.0, (A1n + A2n) / (B1 + B2))
    Fn, a1n, a2n = _functional(Xl, Xr, Yl, Yr, beta_n, cross=True)
    if Fp <= Fn:
        return beta_p, a1p, a2p, False
    return beta_n, a1n, a2n, True


def ffi(Xl, Xr, Yl, Yr, beta, a1, a2, cross):
    if not cross:
        FL = beta * Xl + a1; FR = beta * Xr + a2
    else:
        FL = beta * Xr + a1; FR = beta * Xl + a2
    FLm = FL.mean(axis=0); FRm = FR.mean(axis=0)
    Ylm = Yl.mean(axis=0); Yrm = Yr.mean(axis=0)
    num = d2_rows(FL, FR, FLm[None, :].repeat(FL.shape[0], 0),
                  FRm[None, :].repeat(FR.shape[0], 0)).sum()
    den = d2_rows(Yl, Yr, Ylm[None, :].repeat(Yl.shape[0], 0),
                  Yrm[None, :].repeat(Yr.shape[0], 0)).sum()
    return num / den


def ols(x, y):
    xm, ym = x.mean(), y.mean()
    beta = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    alpha = ym - beta * xm
    yhat = alpha + beta * x
    OFI = ((yhat - ym) ** 2).sum() / ((y - ym) ** 2).sum()
    return beta, alpha, OFI


MARKET_FILE = 'IMOEX2_230101_260513.csv'
STOCKS = {
    'GAZP': 'GAZP_240101_260512-2.csv',
    'VTBR': 'VTBR_240101_260409.csv',
}

mkt = load_finam(MARKET_FILE)
summary = {}
fig, axes = plt.subplots(2, len(STOCKS), figsize=(7 * len(STOCKS), 11))

for col, (name, fpath) in enumerate(STOCKS.items()):
    st = load_finam(fpath)
    m = st.merge(mkt, on='date', suffixes=('_s', '_m')).sort_values('date').reset_index(drop=True)

    Yl1, Yr1, yc1 = triangular_fuzzy(m['open_s'], m['high_s'], m['low_s'], m['close_s'])
    Xl1, Xr1, xc1 = triangular_fuzzy(m['open_m'], m['high_m'], m['low_m'], m['close_m'])
    b_ols1, a_ols1, ofi1 = ols(xc1, yc1)
    b_fls1, a1_1, a2_1, cr1 = fls_beta(Xl1, Xr1, Yl1, Yr1)
    ffi1 = ffi(Xl1, Xr1, Yl1, Yr1, b_fls1, a1_1, a2_1, cr1)

    cs, cm = m['close_s'].values, m['close_m'].values
    cs_prev, cm_prev = np.roll(cs, 1), np.roll(cm, 1)
    sl = slice(1, None)
    Yl2, Yr2, yc2 = gaussian_fuzzy(cs[sl], cs_prev[sl], m['high_s'].values[sl], m['low_s'].values[sl])
    Xl2, Xr2, xc2 = gaussian_fuzzy(cm[sl], cm_prev[sl], m['high_m'].values[sl], m['low_m'].values[sl])
    b_ols2, a_ols2, ofi2 = ols(xc2, yc2)
    b_fls2, a1_2, a2_2, cr2 = fls_beta(Xl2, Xr2, Yl2, Yr2)
    ffi2 = ffi(Xl2, Xr2, Yl2, Yr2, b_fls2, a1_2, a2_2, cr2)

    summary[name] = {
        'OLS Beta 1': b_ols1, 'OFI 1': ofi1, 'FLS Beta 1': b_fls1, 'FFI 1': ffi1,
        'OLS Beta 2': b_ols2, 'OFI 2': ofi2, 'FLS Beta 2': b_fls2, 'FFI 2': ffi2,
    }

    for row, (xc, yc, b_ols, a_ols, b_fls, a1, a2, tag) in enumerate([
        (xc1, yc1, b_ols1, a_ols1, b_fls1, a1_1, a2_1, 'open→close, треуг.'),
        (xc2, yc2, b_ols2, a_ols2, b_fls2, a1_2, a2_2, 'close→close, гаусс.')]):
        ax = axes[row, col] if len(STOCKS) > 1 else axes[row]
        xs = np.linspace(xc.min(), xc.max(), 100)
        ax.scatter(xc, yc, s=18, alpha=0.45, color='#185FA5', label='недели (центры)')
        ax.plot(xs, a_ols + b_ols * xs, color='#A32D2D', lw=2,
                label=f'OLS (чёткая): β={b_ols:.3f}')
        a_center = 0.5 * (a1[-1] + a2[-1])
        ax.plot(xs, b_fls * xs + a_center, color='#3B6D11', lw=2, ls='--',
                label=f'FLS (нечёткая): β={b_fls:.3f}')
        ax.fill_between(xs, b_fls * xs + a1[0], b_fls * xs + a2[0],
                        color='#3B6D11', alpha=0.13, label='нечёткий коридор α')
        ax.axhline(0, color='gray', lw=0.5); ax.axvline(0, color='gray', lw=0.5)
        ax.set_xlabel('доходность IMOEX'); ax.set_ylabel(f'доходность {name}')
        ax.set_title(f'{name}: {tag}'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('capm_fuzzy_plot.png', dpi=120, bbox_inches='tight')

table = pd.DataFrame(summary).round(4)
print('=' * 64)
print('БЕТА-КОЭФФИЦИЕНТЫ: классика (OLS) vs нечёткий МНК (FLS)')
print('Способ 1 = open→close, треугольная фазификация')
print('Способ 2 = close→close, гауссовская фазификация')
print('OFI/FFI — качество подгонки (ближе к 1 — лучше)')
print('=' * 64)
print(table.to_string())
print('\nГрафик сохранён: capm_fuzzy_plot.png')