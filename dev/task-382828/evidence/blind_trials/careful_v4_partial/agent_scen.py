"""Scenario registry for the simulation study."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import *

SV1 = dict(mag_limit=15.5, cz_min=1000.0, cz_max=15000.0, sigma_v=160.0)
SV2 = dict(mag_limit=15.8, cz_min=1200.0, cz_max=14000.0, sigma_v=195.0)
SV3 = dict(mag_limit=15.2, cz_min=1000.0, cz_max=15000.0, sigma_v=160.0)
SV4 = dict(mag_limit=14.8, cz_min=600.0, cz_max=11000.0, sigma_v=300.0)
SV5 = dict(mag_limit=16.2, cz_min=2000.0, cz_max=20000.0, sigma_v=120.0)

PH_S = phi_schechter(alpha=-0.25, etas=2.5, k=4.0)
PH_G = phi_gauss(2.3, 0.22)
PH_M = phi_mix()

SC = {
    'gauss_soft': dict(a=-19.85, b=-7.0, survey=SV1, phi=PH_S, s=s_soft, shape=z_gauss, wmin=0.015),
    'sn_pos_soft': dict(a=-19.85, b=-7.0, survey=SV1, phi=PH_S, s=s_soft,
                        shape=make_skewnorm(lambda e: 4.0 + 0 * e), wmin=0.015),
    'sn_neg_soft': dict(a=-19.6, b=-7.5, survey=SV2, phi=PH_S, s=s_soft,
                        shape=make_skewnorm(lambda e: -4.0 + 0 * e), wmin=0.012),
    'bimodal_soft': dict(a=-20.0, b=-6.5, survey=SV3, phi=PH_S, s=s_soft,
                         shape=make_mix2(0.5, -0.8, 0.6, 0.8, 0.6), wmin=0.018),
    'outlier_lin': dict(a=-19.85, b=-7.0, survey=SV1, phi=PH_G, s=s_lin,
                        shape=make_mix2(0.85, -0.15, 0.7, 0.85, 1.4), wmin=0.015),
    't4_const': dict(a=-19.7, b=-8.0, survey=SV2, phi=PH_G, s=s_const, shape=make_t(4.0), wmin=0.012),
    'unif_explin': dict(a=-20.1, b=-6.0, survey=SV3, phi=PH_M, s=s_explin, shape=z_uniform, wmin=0.018),
    'logn_soft': dict(a=-19.85, b=-7.0, survey=SV4, phi=PH_S, s=s_soft, shape=make_lognorm(0.5), wmin=0.02),
    'lognneg_lin': dict(a=-19.5, b=-7.8, survey=SV5, phi=PH_G, s=s_lin, shape=make_lognorm(0.5, -1.0), wmin=0.012),
    'skewflip_soft': dict(a=-19.85, b=-7.0, survey=SV1, phi=PH_S, s=s_soft,
                          shape=make_skewnorm(lambda e: np.clip(-12.0 * (e - 2.5), -6, 6)), wmin=0.015),
    'alap_bump': dict(a=-19.9, b=-7.2, survey=SV3, phi=PH_S, s=s_bump, shape=make_laplace_asym(1.4), wmin=0.018),
    'mixeta_soft': dict(a=-19.6, b=-7.5, survey=SV2, phi=PH_M, s=s_soft,
                        shape=make_mix_eta(z_gauss, make_lognorm(0.6), lambda e: 1 / (1 + np.exp(-(e - 2.5) / 0.1))),
                        wmin=0.012),
}

import pandas as _pd
_here0 = os.path.dirname(os.path.abspath(__file__))
ERR = {}
for _i in (1, 2, 3):
    _d = _pd.read_csv(os.path.join(_here0, '..', 'data', 'survey_%d' % _i, 'galaxies.csv'))
    ERR[_i] = (_d.mag_err.to_numpy(), _d.logw_err.to_numpy())
_k = 0
for _n, _sp in SC.items():
    _sp['err_table'] = ERR[1 + _k % 3]
    _sp['err_scale'] = [1.0, 0.7, 1.3, 1.0, 1.0, 0.5, 1.0][_k % 7]
    _k += 1

# parametric-bootstrap scenarios from the fits to the development surveys (if tables exist)
_here = os.path.dirname(os.path.abspath(__file__))
for _i, _sv in ((1, SV1), (2, SV2), (3, SV3)):
    _f = os.path.join(_here, 'boot_dev%d.npz' % _i)
    if os.path.exists(_f):
        _t = np.load(_f)
        SC['boot%d' % _i] = dict(a=float(_t['a']), b=float(_t['b']), survey=_sv,
                                 phi=phi_table(_t['eta'], _t['phi']),
                                 s=lambda e: np.ones_like(np.asarray(e, float)),
                                 shape=make_table_shape(_t['eta'], _t['qtab']), wmin=float(_t['wmin']), err_table=ERR[_i])


# flexible-fit bootstrap truths and dev-like scenarios with other scatter families
for _i, _sv in ((1, SV1), (2, SV2), (3, SV3)):
    _f = os.path.join(_here, 'boot_dev%df.npz' % _i)
    if os.path.exists(_f):
        _t = np.load(_f)
        SC['boot%df' % _i] = dict(a=float(_t['a']), b=float(_t['b']), survey=_sv,
                                  phi=phi_table(_t['eta'], _t['phi']),
                                  s=lambda e: np.ones_like(np.asarray(e, float)),
                                  shape=make_table_shape(_t['eta'], _t['qtab']), err_table=ERR[_i])
    _f = os.path.join(_here, 'boot_dev%d.npz' % _i)
    if os.path.exists(_f):
        _t = np.load(_f)
        _phi = phi_table(_t['eta'], _t['phi'])
        _sd = np.array([np.sqrt(np.mean(_t['qtab'][j, 1:-1] ** 2)) for j in range(len(_t['eta']))])
        _st = s_table(_t['eta'].copy(), _sd)
        _a, _b = float(_t['a']), float(_t['b'])
        SC['d%d_beta' % _i] = dict(a=_a, b=_b, survey=_sv, phi=_phi, s=_st, err_table=ERR[_i],
                                   shape=make_beta(lambda e: np.clip(3.5 - 4.0 * (e - 2.5), 1.6, 6.0),
                                                   lambda e: np.clip(3.5 + 4.0 * (e - 2.5), 1.6, 6.0)))
        SC['d%d_snflip' % _i] = dict(a=_a, b=_b, survey=_sv, phi=_phi, s=_st, err_table=ERR[_i],
                                     shape=make_skewnorm(lambda e: np.clip(-10.0 * (e - 2.5), -5, 5)))
        SC['d%d_gn3' % _i] = dict(a=_a, b=_b, survey=_sv, phi=_phi, s=_st, err_table=ERR[_i], shape=make_gennorm(3.0))
        SC['d%d_gauss' % _i] = dict(a=_a, b=_b, survey=_sv, phi=_phi, s=_st, err_table=ERR[_i], shape=z_gauss)
        SC['d%d_sn4' % _i] = dict(a=_a, b=_b, survey=_sv, phi=_phi, s=_st, err_table=ERR[_i],
                                  shape=make_skewnorm(lambda e: 4.0 + 0 * e))
        SC['d%d_logn' % _i] = dict(a=_a, b=_b, survey=_sv, phi=_phi, s=_st, err_table=ERR[_i],
                                   shape=make_lognorm(0.45, -1.0))
