"""
slice_mode.py — tryb „Skrawek: gabazyna” w aplikacji interactive_dg.py.

Protokół jak u Madara (2019): kilka pociągów impulsów ok. 10 Hz po 2 s, każdy powtórzony; każdy impuls to salwa
we wszystkich włóknach drogi przeszywającej. Ta sama sieć i te same komórki przed gabazyną i po niej.
Model, punkt kalibracji i miary pochodzą wprost z experiments/dg_core (nic nie jest tu powielone).
"""
from __future__ import annotations

import importlib
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_EXP_DIR = str(Path(__file__).resolve().parent / 'experiments')
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)
if sys.path_importer_cache.get(_EXP_DIR) is None:
    sys.path_importer_cache.pop(_EXP_DIR, None)
importlib.invalidate_caches()
from dg_core import DGConfig, make_connectivity                                    # noqa: E402
from dg_core.exvivo import (EXVIVO_BEST, K_GC_VREST76, correlated_trains, exvivo_config,   # noqa: E402
                            run_protocol_batched)
from dg_core.io_madar import similarity                                            # noqa: E402

C_CTRL, C_GZN, C_DATA = '#4D4D4D', '#D55E00', '#009E73'
VARIANTS = {
    'A: fazowe −30%, toniczne −30%': (30, 30),
    'B: fazowe −71%, toniczne bez zmian': (71, 0),
    'tylko fazowe −30%': (30, 0),
    'własny': None,
}
# Madar i in. 2019 (BioStudies S-BSST219), gabazyna 100 nM, 7 komórek ziarnistych, R_in ≈ 0.76, bin 10 ms,
# 10 powtórzeń, nasz odczyt: [kwartyl 1, mediana, kwartyl 3] przed i po (calib_exvivo/results/madar_targets.json).
MADAR = {
    'fr': [[1.13, 3.04, 4.56], [4.29, 7.5, 8.98]],
    'Rw': [[0.37, 0.49, 0.54], [0.64, 0.8, 0.84]],
    'Rb': [[0.14, 0.29, 0.32], [0.32, 0.55, 0.58]],
    'sep': [[0.44, 0.47, 0.62], [0.17, 0.21, 0.44]],
}
MADAR_RATIO = 1.6
LAB = {'fr': 'Częstotliwość GC [Hz]', 'Rw': 'R_w — powtarzalność', 'Rb': 'R_b — podobieństwo wyjść', 'sep': 'R_in − R_b — separacja'}


def _config(W_FS_GC, W_FS_FS, K_GC, K_sd, phasic, tonic) -> DGConfig:
    b = dict(EXVIVO_BEST, W_FS_GC=W_FS_GC, W_FS_FS=W_FS_FS)
    cfg = exvivo_config(DGConfig(K_GC=K_GC, tau_in_gc=8.0, K_GC_sd=K_sd), b.pop('W_volley'), b.pop('p_rel'), **b)
    return replace(cfg, W_FS_GC=cfg.W_FS_GC * (1 - phasic / 100), K_GC=cfg.K_GC * (1 - tonic / 100))


@st.cache_data(show_spinner=False, max_entries=12)
def _run(W_FS_GC, W_FS_FS, K_GC, K_sd, phasic, tonic, R_in, n_rep, net, trains) -> dict:
    """Jedna próba (kontrola to phasic = tonic = 0). Pamiętana, więc zmiana samej dawki nie liczy kontroli drugi raz."""
    cfg = _config(W_FS_GC, W_FS_FS, K_GC, K_sd, phasic, tonic)
    stim = correlated_trains(R_in, seed=trains)
    run = run_protocol_batched(cfg, make_connectivity(cfg, seed=net), stim, n_rep, seed=net)
    m = []
    with np.errstate(all='ignore'):
        for cell in run['gc']:
            s = similarity(stim, cell)
            m.append((s['fr_hz'], s['R_w'], s['R_b'], s['R_in'] - s['R_b']))
    m = np.array(m)
    return {'gc': run['gc'], 'stim': stim, 'R_in': s['R_in'], 'fs_hz': float(np.mean([len(t) for c in run['fs'] for t in c]) / 2.0),
            'fr': m[:, 0], 'Rw': m[:, 1], 'Rb': m[:, 2], 'sep': m[:, 3]}


def _raster(ax, run, cell, n_rep, title, color):
    n_st = len(run['stim'])
    for s in range(n_st):
        y0 = s * (n_rep + 2)
        ax.vlines(run['stim'][s], y0 - 1.3, y0 - 0.5, color='#2E7D32', lw=0.8)
        for r in range(n_rep):
            t = run['gc'][cell][s + n_st * r]
            ax.vlines(t, y0 + r - 0.4, y0 + r + 0.4, color=color, lw=1.0)
    ax.set(title=title, xlim=(0, 2), xlabel='czas [s]', yticks=[s * (n_rep + 2) + n_rep / 2 - 0.5 for s in range(n_st)],
           yticklabels=[f'pociąg {s + 1}' for s in range(n_st)])
    ax.set_ylim(n_st * (n_rep + 2) - 1.5, -2)


def render():
    with st.sidebar:
        st.header('Gabazyna')
        v = st.selectbox('Co blokuje gabazyna?', list(VARIANTS), index=0,
                         help='A i B to dwa warianty, dla których zapisaliśmy przewidywania przed analizą nowych nagrań. '
                              'Siedem par komórek Madara nie rozstrzyga między nimi.')
        own = VARIANTS[v] is None
        phasic = st.slider('Blok hamowania fazowego FS→GC [%]', 0, 100, 30, step=5) if own else VARIANTS[v][0]
        tonic = st.slider('Blok hamowania tonicznego GC [%]', 0, 100, 0, step=5) if own else VARIANTS[v][1]
        st.markdown('---')
        st.header('Protokół')
        R_in = st.select_slider('R_in  (podobieństwo pociągów)', [0.5, 0.75, 0.95], value=0.75)
        n_rep = st.select_slider('Powtórzenia każdego pociągu', [3, 5, 10], value=5)
        trains = st.number_input('Zestaw pociągów (losowanie)', 0, 99, 0)
        net = st.number_input('Sieć (losowanie połączeń)', 0, 99, 0)
        st.markdown('---')
        with st.expander('Obwód (punkt kalibracji do skrawka)'):
            W_FS_GC = st.slider('W FS→GC  (hamowanie fazowe, mV)', 0.0, 8.0, float(EXVIVO_BEST['W_FS_GC']), step=0.5)
            W_FS_FS = st.slider('W FS→FS  (wzajemne hamowanie FS, mV)', 0.0, 5.0, float(EXVIVO_BEST['W_FS_FS']), step=0.5)
            K_GC = st.slider('K_tonic GC  (6.24 = V_rest −76 mV)', 0.0, 14.0, K_GC_VREST76, step=0.01)
            K_sd = st.slider('Zróżnicowanie K między GC (SD)', 0.0, 5.0, 2.5, step=0.5)
        go = st.button('▶ Uruchom protokół', type='primary', width='stretch')
        st.caption('Przy 5 powtórzeniach ok. 1–2 min na jednym rdzeniu. Zmiana samej gabazyny nie liczy kontroli od nowa.')

    st.subheader('Skrawek: kontrola i gabazyna, protokół w stylu Madara')
    st.markdown('Pięć pociągów impulsów ok. 10 Hz po 2 s; każdy impuls pobudza wszystkie włókna drogi przeszywającej. '
                'Porównujemy **te same komórki** przed gabazyną i po niej. **R_w** mówi, czy komórka odpowiada tak samo na to samo '
                'wejście; **R_b**, jak podobne są odpowiedzi na różne wejścia.')
    key = (W_FS_GC, W_FS_FS, K_GC, K_sd, phasic, tonic, R_in, n_rep, int(net), int(trains))
    if go:
        t0 = time.time()
        with st.spinner('Kontrola…'):
            ctrl = _run(*key[:4], 0, 0, *key[6:])
        with st.spinner('Gabazyna…'):
            gzn = _run(*key)
        st.session_state.slice = dict(key=key, ctrl=ctrl, gzn=gzn, elapsed=time.time() - t0)
    d = st.session_state.get('slice')
    if d is None:
        st.info('Wybierz wariant i naciśnij ▶ Uruchom protokół w panelu bocznym.')
        return
    if d['key'] != key:
        st.warning('Parametry zmieniły się od ostatniego przebiegu. Poniżej wyniki dla poprzednich ustawień.')
    ctrl, gzn, (*_, ph, to, _, rep, _, _) = d['ctrl'], d['gzn'], d['key']
    keep = np.flatnonzero(ctrl['fr'] > 0.2)
    if len(keep) == 0:
        st.error('Żadna komórka ziarnista nie odpowiada w kontroli (> 0.2 Hz). Zmniejsz hamowanie.')
        return
    med = lambda r, k: float(np.nanmedian(r[k][keep]))
    q = lambda x: '{1:.2f} [{0:.2f}–{2:.2f}]'.format(*np.nanpercentile(x, [25, 50, 75]))

    cols = st.columns(4)
    ratio = float(np.median(gzn['fr'][keep] / ctrl['fr'][keep]))
    cols[0].metric('Częstotliwość GC', f"{med(gzn, 'fr'):.1f} Hz", delta=f"×{ratio:.2f} (kontrola {med(ctrl, 'fr'):.1f} Hz)", delta_color='off')
    for c, k, n in zip(cols[1:], ('Rw', 'Rb', 'sep'), ('R_w', 'R_b', 'Separacja R_in − R_b')):
        c.metric(n, f'{med(gzn, k):.2f}', delta=f'{med(gzn, k) - med(ctrl, k):+.2f} względem kontroli', delta_color='off')
    st.caption(f'Mediany po {len(keep)} komórkach, które w kontroli odpalały powyżej 0.2 Hz. Fazowe −{ph}%, toniczne −{to}%; '
               f"uzyskane R_in = {ctrl['R_in']:.2f}; FS {ctrl['fs_hz']:.1f} → {gzn['fs_hz']:.1f} Hz; liczone {d['elapsed']:.0f} s.")

    # ── komórki parami, z danymi Madara ──
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, k in zip(axes, LAB):
        show = rng.choice(keep, min(40, len(keep)), replace=False)
        ax.plot([0, 1], np.array([ctrl[k][show], gzn[k][show]]), color='0.75', lw=0.6, zorder=1)
        ax.plot([0, 1], [med(ctrl, k), med(gzn, k)], color=C_GZN, marker='D', lw=2.2, zorder=3, label='model, mediana')
        if key_rin(d) == 0.75 and k in MADAR:
            a = np.array(MADAR[k])
            ax.errorbar([-0.08, 1.08], a[:, 1], yerr=[a[:, 1] - a[:, 0], a[:, 2] - a[:, 1]], color=C_DATA, marker='o', lw=1.6,
                        capsize=3, zorder=4, label='dane Madara, mediana i IQR')
        ax.set(xticks=[0, 1], xticklabels=['kontrola', 'gabazyna'], xlim=(-0.3, 1.3))
        ax.set_title(LAB[k], fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc='upper left')
    fig.tight_layout(); st.pyplot(fig, width='stretch'); plt.close(fig)

    st.dataframe({'miara (bin 10 ms)': list(LAB.values()),
                  'kontrola, mediana [IQR]': [q(ctrl[k][keep]) for k in LAB],
                  'gabazyna, mediana [IQR]': [q(gzn[k][keep]) for k in LAB],
                  'zmiana w parach': [q(gzn[k][keep] - ctrl[k][keep]) for k in LAB],
                  'dane Madara, mediany': [f'{MADAR[k][0][1]:.2f} → {MADAR[k][1][1]:.2f}' if k in MADAR else '—' for k in LAB]},
                 hide_index=True, width='stretch')
    st.caption(f'Dane: Madar i in. 2019, 7 komórek, gabazyna 100 nM, R_in ≈ 0.76, 10 powtórzeń; częstotliwość rośnie tam ×{MADAR_RATIO} '
               '(mediana w parach). Na wykresach dane pojawiają się tylko dla R_in = 0.75.')

    # ── pojedyncza komórka ──
    st.markdown('**Odpowiedzi jednej komórki** — zielone kreski to impulsy wejściowe, wiersze to powtórzenia')
    order = keep[np.argsort(ctrl['fr'][keep])]
    i = st.slider('Komórka (od najrzadziej do najczęściej odpalającej)', 1, len(order), len(order) // 2 + 1) - 1 if len(order) > 1 else 0
    c = int(order[i])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, r, n, col in ((axes[0], ctrl, 'kontrola', C_CTRL), (axes[1], gzn, 'gabazyna', C_GZN)):
        _raster(ax, r, c, rep, f"{n}: {r['fr'][c]:.1f} Hz, R_w = {r['Rw'][c]:.2f}, R_b = {r['Rb'][c]:.2f}", col)
    fig.tight_layout(); st.pyplot(fig, width='stretch'); plt.close(fig)

    with st.expander('Co warto wiedzieć o tym trybie'):
        st.markdown(
            '- Model jest skalibrowany do nagrań Madara z kontrolą i gabazyną (200 komórek ziarnistych). Dobrze oddaje kierunki zmian, '
            'słabiej poziom R_w w innych protokołach.\n'
            '- Pociągi są losowane w aplikacji w stylu protokołów Madara. Zapisane przewidywania liczyliśmy na oryginalnych protokołach '
            'i trzech sieciach, więc liczby tutaj będą się nieco różnić, zwłaszcza R_b.\n'
            '- Komórki w modelu nie odpalają burstami, a w nagraniach po gabazynie tak.\n'
            '- Przy bardzo małej aktywności separacja rośnie, bo odpowiedzi przestają być powtarzalne. Dlatego R_w trzeba czytać razem z separacją.')


def key_rin(d) -> float:
    return d['key'][6]
