"""Análise na validação (teste não usado):
1. Poder preditivo de cada fator isolado e da ablação (todos menos um), com regressão logística.
2. Baseline de regra: média móvel do dólar. O N é escolhido no TREINO e medido na VALIDAÇÃO.

Saída: saidas/analise_fatores_validacao.md
"""
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ambiente as amb  # noqa: E402
import avaliacao  # noqa: E402
import dados  # noqa: E402

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"
JANELAS_MM = [4, 8, 12, 26, 52]
CUSTO = 0.001


def logistica(treino, validacao, colunas):
    media, desvio = amb.normalizar(treino, colunas)
    X_tr = (treino[colunas].values - media) / desvio
    X_va = (validacao[colunas].values - media) / desvio
    y_tr = (treino["alvo"].values > 0).astype(int)
    y_va = (validacao["alvo"].values > 0).astype(int)
    clf = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    return clf.score(X_tr, y_tr) * 100, clf.score(X_va, y_va) * 100


def media_movel(tabela, n, indice):
    """Posição de cada sexta: +1 se o dólar está acima da média dos últimos n semanas, −1 se abaixo.
    Usa só o passado (inclui a sexta atual, conhecida no fechamento). Sem histórico suficiente: fora (0)."""
    dolar = tabela["dolar"]
    mm = dolar.rolling(n).mean()
    pos = pd.Series(np.where(dolar > mm, 1.0, -1.0), index=dolar.index)
    pos[mm.isna()] = 0.0
    return pos.reindex(indice)


def simular_regra(pos, alvos, custo=CUSTO):
    trocas = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * alvos - custo * 100 * trocas


def main():
    warnings.filterwarnings("ignore")
    tabela = dados.montar()
    f = amb.preparar(tabela)
    treino, validacao, _ = amb.dividir(f)
    periodo = f"{validacao.index.min():%Y-%m} a {validacao.index.max():%Y-%m}"

    linhas = [
        f"# Análise de fatores e baseline (validação: {periodo})",
        f"Gerado em {datetime.now():%Y-%m-%d %H:%M}. Teste não utilizado.",
        "",
        "## 1. Regressão logística por fator",
        "| Conjunto | Treino (%) | Validação (%) |",
        "|---|---|---|",
    ]
    for c in amb.COLUNAS:
        tr, va = logistica(treino, validacao, [c])
        linhas.append(f"| só {c} | {tr:.1f} | {va:.1f} |")
    tr, va = logistica(treino, validacao, amb.COLUNAS)
    linhas.append(f"| todos | {tr:.1f} | {va:.1f} |")
    for c in amb.COLUNAS:
        tr, va = logistica(treino, validacao, [x for x in amb.COLUNAS if x != c])
        linhas.append(f"| todos menos {c} | {tr:.1f} | {va:.1f} |")

    # N escolhido no treino (maior retorno no período de treino)
    melhor_n, melhor_ret = None, -np.inf
    for n in JANELAS_MM:
        pos = media_movel(tabela, n, treino.index).values
        ret = float(simular_regra(pos, treino["alvo"].values * 100).sum())
        if ret > melhor_ret:
            melhor_n, melhor_ret = n, ret

    pos_v = media_movel(tabela, melhor_n, validacao.index).values
    alvos_v = validacao["alvo"].values * 100
    m = avaliacao.metricas(simular_regra(pos_v, alvos_v), pos_v, alvos_v)
    linhas += [
        "",
        f"## 2. Média móvel do dólar (N = {melhor_n} semanas, escolhido no treino)",
        "| Estratégia | Retorno acumulado (%) | Maior queda (%) | Acerto de direção (%) | Trocas |",
        "|---|---|---|---|---|",
        f"| Média móvel {melhor_n} | {m['retorno']:.2f} | {m['queda']:.2f} | {m['acerto']:.1f} | {m['trocas']} |",
    ]

    SAIDAS.mkdir(parents=True, exist_ok=True)
    caminho = SAIDAS / "analise_fatores_validacao.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("\n".join(linhas))
    print("->", caminho)


if __name__ == "__main__":
    main()
