# ==========================================================
# Métricas offline para avaliar um MIDI gerado a partir de um sinal de tremor
#
# IMPORTANTE (para o documento e para os orientadores):
#   Com FONTE: as características de altura/ritmo do grupo B (notas_distintas,
#   faixa_semitons, salto_medio_semitons, n_notas, notas_por_s) seguem
#   Yang & Lerch, "On the evaluation of generative models in music" (pitch count,
#   pitch range, average pitch interval, note count). No artigo elas comparam um
#   conjunto gerado com um de treino; aqui descrevem um MIDI só.
#   PRÓPRIAS (sem fonte): audibilidade, entropia, saltos grandes, CV dos
#   intervalos, fidelidade e discriminação. Grupos:
#     A) Audibilidade  - o MIDI tem notas que dá para ouvir?
#     B) Estabilidade  - o MIDI soa "caótico" ou "metrônomo"?
#     C) Fidelidade    - a música acompanha o sinal? (precisa do sinal)
#   Os limiares (50 ms, salto de 7 semitons, 30 de velocity) são parâmetros
#   ajustáveis, escolhidos por mim; mudem se o grupo preferir outros.
#   Escuta humana (acerto contra o acaso, como em Weger et al. 2016) continua
#   sendo o padrão da literatura e fica para uma etapa seguinte.
#
# Uso no Colab:
#   from metricas_midi import metricas, tabela
#   m = metricas('NLS162_3.1_analise_rms.mid', sinal=df['L_Wrist_Gyr_Y'].values, fs=100)
#   tabela({'1_butterworth': ('a.mid', sinal), '3_rms': ('c.mid', sinal)})
# ==========================================================
import numpy as np
import mido
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import spearmanr

# --- limiares (escolhas minhas, ajustáveis) ---
DUR_MIN_S = 0.05        # nota mais curta que isto é "clique", não nota
VEL_BAIXA = 30          # velocity abaixo disto é quase inaudível
SALTO_GRANDE = 7        # semitons (quinta justa) ou mais = salto grande
FAIXA_NOTAS = (48, 84)  # faixa C3-C6 usada por Nown et al. (2024)
BANDA_TREMOR = (3.0, 12.0)


def le_notas(caminho):
    """Retorna lista de (inicio_s, fim_s, nota, velocity) e a duração total em s."""
    mid = mido.MidiFile(caminho)
    t = 0.0
    ativas, notas = {}, []
    for msg in mid:                      # iterar o arquivo já dá o tempo em segundos
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            ativas.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type in ('note_off', 'note_on'):
            pilha = ativas.get((msg.channel, msg.note))
            if pilha:
                ini, vel = pilha.pop(0)
                notas.append((ini, t, msg.note, vel))
    notas.sort()
    return notas, mid.length


def _shannon_norm(x):
    if len(x) == 0:
        return np.nan
    _, c = np.unique(x, return_counts=True)
    p = c / c.sum()
    h = -(p * np.log2(p)).sum()
    return h / np.log2(len(c)) if len(c) > 1 else 0.0


def _silencio(notas, dur):
    """Fração do tempo sem nenhuma nota soando."""
    if not notas or dur <= 0:
        return 1.0
    ev = sorted((i, f) for i, f, _, _ in notas)
    cobertura, fim_atual = 0.0, 0.0
    for i, f in ev:
        i = max(i, fim_atual)
        if f > i:
            cobertura += f - i
            fim_atual = f
    return max(0.0, 1.0 - cobertura / dur)


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 5 or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan
    return float(spearmanr(a[m], b[m])[0])


def fidelidade(notas, dur, sinal, fs, janela_s=1.0):
    """Spearman entre o que o sinal fez em cada janela e o que a música fez."""
    x = np.asarray(sinal, float)
    sos = butter(4, BANDA_TREMOR, btype='band', fs=fs, output='sos')
    xf = sosfiltfilt(sos, x - np.nanmean(x))
    n = int(janela_s * fs)
    rms, fdom, vel_m, dens, alt_m = [], [], [], [], []
    for k in range(0, min(len(xf), int(dur * fs)) - n + 1, n):
        t0, t1 = k / fs, k / fs + janela_s
        j = xf[k:k + n]
        rms.append(np.sqrt(np.mean(j ** 2)))
        f, p = welch(j, fs=fs, nperseg=n, nfft=1024)
        m = (f >= 3) & (f <= 8)
        fdom.append(f[m][np.argmax(p[m])])
        na = [(i, nt, v) for i, _, nt, v in notas if t0 <= i < t1]
        dens.append(len(na) / janela_s)
        vel_m.append(np.mean([v for _, _, v in na]) if na else 0.0)
        alt_m.append(np.mean([nt for _, nt, _ in na]) if na else np.nan)
    return {
        'corr_RMS_vs_velocity': _corr(rms, vel_m),
        'corr_RMS_vs_densidade_notas': _corr(rms, dens),
        'corr_RMS_vs_altura': _corr(rms, alt_m),
        'corr_freq_dominante_vs_altura': _corr(fdom, alt_m),
    }


def metricas(caminho_midi, sinal=None, fs=100.0, janela_s=1.0):
    notas, dur = le_notas(caminho_midi)
    r = {'arquivo': caminho_midi, 'duracao_s': round(dur, 1), 'n_notas': len(notas)}
    if not notas:
        return r
    ini = np.array([n[0] for n in notas]); fim = np.array([n[1] for n in notas])
    alt = np.array([n[2] for n in notas]); vel = np.array([n[3] for n in notas])
    durs = fim - ini
    # A) audibilidade
    r['notas_por_s'] = len(notas) / dur
    r['pct_notas_curtas'] = float(np.mean(durs < DUR_MIN_S))
    r['dur_mediana_nota_s'] = float(np.median(durs))
    r['pct_velocity_baixa'] = float(np.mean(vel < VEL_BAIXA))
    r['velocity_media'] = float(vel.mean())
    r['pct_silencio'] = _silencio(notas, dur)
    r['pct_fora_48_84'] = float(np.mean((alt < FAIXA_NOTAS[0]) | (alt > FAIXA_NOTAS[1])))
    # B) estabilidade / "caos" / "metrônomo"
    r['notas_distintas'] = int(len(np.unique(alt)))
    r['faixa_semitons'] = int(alt.max() - alt.min())
    r['entropia_alturas_0a1'] = _shannon_norm(alt)
    sal = np.abs(np.diff(alt)) if len(alt) > 1 else np.array([])
    r['pct_saltos_grandes'] = float(np.mean(sal >= SALTO_GRANDE)) if len(sal) else np.nan
    r['salto_medio_semitons'] = float(sal.mean()) if len(sal) else np.nan
    r['pct_mesma_nota_seguida'] = float(np.mean(sal == 0)) if len(sal) else np.nan
    ioi = np.diff(ini)
    # CV ~ 0 = ritmo perfeitamente regular (metrônomo); alto = irregular
    r['cv_intervalo_entre_notas'] = float(ioi.std() / ioi.mean()) if len(ioi) > 1 and ioi.mean() > 0 else np.nan
    # C) fidelidade ao sinal
    if sinal is not None:
        r.update(fidelidade(notas, dur, sinal, fs, janela_s))
    return r


def tabela(entradas, janela_s=1.0, fs=100.0):
    """entradas = {rotulo: (caminho_midi, sinal_ou_None)} -> DataFrame (transposto, fácil de ler)."""
    import pandas as pd
    linhas = {k: metricas(m, sinal=s, fs=fs, janela_s=janela_s) for k, (m, s) in entradas.items()}
    return pd.DataFrame(linhas).drop(index='arquivo', errors='ignore')


def compara_grupos(df_metricas, grupos):
    """Mann-Whitney por métrica. grupos = {rotulo: 'tremor' ou 'controle'}.
    Precisa de VÁRIOS participantes por grupo; com 1 ou 2 por grupo não conclui nada."""
    import pandas as pd
    from scipy.stats import mannwhitneyu
    g = pd.Series(grupos)
    a = df_metricas.loc[:, [c for c in df_metricas.columns if g.get(c) == 'tremor']]
    b = df_metricas.loc[:, [c for c in df_metricas.columns if g.get(c) == 'controle']]
    out = {}
    for met in df_metricas.index:
        x = pd.to_numeric(a.loc[met], errors='coerce').dropna()
        y = pd.to_numeric(b.loc[met], errors='coerce').dropna()
        if len(x) >= 3 and len(y) >= 3:
            out[met] = mannwhitneyu(x, y).pvalue
    return pd.Series(out, name='p_valor')


if __name__ == '__main__':
    import sys
    for p in sys.argv[1:]:
        for k, v in metricas(p).items():
            print(f'{k}: {v}')
        print('-' * 40)
