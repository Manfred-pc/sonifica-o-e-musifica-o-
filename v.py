# ==========================================================
# v.py - Triagem espectral (Welch) do tremor nos 8 participantes
#
# Para cada participante, calcula o espectro de cada canal de punho
# (acelerômetro e giroscópio, eixos X/Y/Z, lados L/R) e informa:
#   pico_Hz            frequência do pico na faixa 3-8 Hz
#   frac_energia_3_8Hz fração da energia (0,5-20 Hz) que cai em 3-8 Hz
#   destaque_pico      altura do pico / mediana do espectro
#   persistencia_2s    fração de janelas de 2 s em que o pico fica em 3-8 Hz
# Limiares de decisão (ex.: fração > 0,30) são escolha própria.
#
# Uso no Colab: ajuste PASTA para onde estão os CSVs (ex.: Google Drive).
# ==========================================================
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

PASTA = '.'            # ex.: '/content/drive/MyDrive/pibic/dados'
FS = 100.0
BANDA = (3.0, 8.0)     # faixa clássica do tremor parkinsoniano
TOTAL = (0.5, 20.0)    # faixa total de referência do movimento

PARTICIPANTES = [
    ('NLS162_Balance', 'tremor'),
    ('WPD015_Balance', 'tremor'),
    ('WPD022_Balance', 'tremor'),
    ('WPD029_Balance', 'tremor'),
    ('NLS002_Balance', 'tremor'),
    ('HC100_Balance',  'controle'),
    ('HC101_Balance',  'controle'),
    ('HC105_Balance',  'controle'),
]

CANAIS = [
    f'{lado}_Wrist_{tipo}_{eixo}'
    for lado in ['L', 'R']
    for tipo in ['Acc', 'Gyr']
    for eixo in ['X', 'Y', 'Z']
]


def achar_csv(prefixo):
    candidatos = sorted(glob.glob(os.path.join(PASTA, f'{prefixo}*.csv')))
    if not candidatos:
        raise FileNotFoundError(f'Arquivo não encontrado: {PASTA}/{prefixo}*.csv')
    return candidatos[0]


def analisa(sinal, fs=FS):
    x = np.asarray(sinal, float)
    x = x[~np.isnan(x)]
    f, p = welch(x - x.mean(), fs=fs, nperseg=int(4 * fs), noverlap=int(2 * fs))
    m = (f >= BANDA[0]) & (f <= BANDA[1])
    t = (f >= TOTAL[0]) & (f <= TOTAL[1])
    i = np.argmax(p[m])
    f_pico = f[m][i]
    frac = p[m].sum() / p[t].sum()
    destaque = p[m][i] / np.median(p[t])

    # Persistência: fração de janelas de 2 s em que o pico cai dentro de 3-8 Hz
    win = int(2 * fs)
    hits, tot = 0, 0
    for ini in range(0, len(x) - win + 1, win):
        seg = x[ini:ini + win]
        fw, pw = welch(seg - seg.mean(), fs=fs, nperseg=win)
        tw = (fw >= TOTAL[0]) & (fw <= TOTAL[1])
        fp_win = fw[tw][np.argmax(pw[tw])]
        if BANDA[0] <= fp_win <= BANDA[1]:
            hits += 1
        tot += 1
    persistencia = hits / max(tot, 1)

    return f, p, {
        'pico_Hz': round(float(f_pico), 2),
        'frac_energia_3_8Hz': round(float(frac), 3),
        'destaque_pico': round(float(destaque), 1),
        'persistencia_2s': round(float(persistencia), 3),
    }


if __name__ == '__main__':
    resumo_geral = []

    for prefixo, grupo in PARTICIPANTES:
        arq = achar_csv(prefixo)
        df = pd.read_csv(arq, low_memory=False)
        presentes = [c for c in CANAIS if c in df.columns]

        fig, axes = plt.subplots(4, 3, figsize=(13, 10), sharex=True)
        axes = axes.ravel()
        linhas = []

        for ax, c in zip(axes, presentes):
            f, p, m = analisa(df[c].values)
            m['canal'] = c
            m['participante'] = prefixo.replace('_Balance', '')
            m['grupo'] = grupo
            m['arquivo'] = arq
            linhas.append(m)

            ax.semilogy(f, p, lw=0.9, color='#1f4e78')
            ax.axvspan(*BANDA, color='#f4b183', alpha=0.35)
            ax.set_xlim(0, 20)
            ax.set_title(f"{c} | {m['pico_Hz']} Hz ({m['frac_energia_3_8Hz']*100:.0f}%)", fontsize=8.5)
            ax.grid(True, alpha=0.25)

        for ax in axes[len(presentes):]:
            ax.axis('off')

        fig.suptitle(f'Densidade Espectral de Potência (Welch) - {arq} [{grupo}]', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(PASTA, f'{prefixo}_espectros.png'), dpi=150)
        plt.close(fig)

        tab = pd.DataFrame(linhas).sort_values('frac_energia_3_8Hz', ascending=False)
        print(f'\n=== {arq} ({grupo}) - Top 3 canais ===')
        print(tab[['canal', 'pico_Hz', 'frac_energia_3_8Hz', 'destaque_pico', 'persistencia_2s']].head(3).to_string(index=False))

        # Guarda o melhor canal de giroscópio de cada participante
        melhor_gyr = tab[tab['canal'].str.contains('_Gyr_')].iloc[0].to_dict()
        resumo_geral.append(melhor_gyr)

    df_resumo = pd.DataFrame(resumo_geral)[
        ['participante', 'grupo', 'arquivo', 'canal', 'pico_Hz',
         'frac_energia_3_8Hz', 'destaque_pico', 'persistencia_2s']
    ]
    df_resumo.to_csv(os.path.join(PASTA, 'triagem_espectral_8_participantes.csv'), index=False)
    print('\n=== RESUMO GERAL (MELHOR CANAL DE GIROSCÓPIO POR PARTICIPANTE) ===')
    print(df_resumo.to_string(index=False))
    print('\nArquivos salvos: triagem_espectral_8_participantes.csv e 8 imagens *_espectros.png')
