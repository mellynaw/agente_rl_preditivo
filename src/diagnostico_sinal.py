"""Diagnóstico: há algum sinal previsível nos fatores? Usa SOMENTE treino e validação.

Regressão logística simples (sem RL) prevendo se o dólar sobe na semana seguinte.
Se ela também não bate 50% na validação, o problema está nos dados, não no agente.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ambiente as amb  # noqa: E402
import dados  # noqa: E402


def main():
    f = amb.preparar(dados.montar())
    treino, validacao, _ = amb.dividir(f)
    media, desvio = amb.normalizar(treino, amb.COLUNAS)
    X_tr = (treino[amb.COLUNAS].values - media) / desvio
    X_va = (validacao[amb.COLUNAS].values - media) / desvio
    y_tr = (treino["alvo"].values > 0).astype(int)
    y_va = (validacao["alvo"].values > 0).astype(int)

    clf = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    acerto_tr = clf.score(X_tr, y_tr) * 100
    acerto_va = clf.score(X_va, y_va) * 100
    base_va = max(y_va.mean(), 1 - y_va.mean()) * 100  # chutar sempre a classe mais comum
    print(f"treino: {acerto_tr:.1f}% | validação: {acerto_va:.1f}% | chute da classe mais comum na validação: {base_va:.1f}%")
    for nome, coef in zip(amb.COLUNAS, clf.coef_[0]):
        print(f"  {nome:16s} {coef:+.3f}")


if __name__ == "__main__":
    main()
