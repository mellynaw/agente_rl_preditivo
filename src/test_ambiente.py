"""Testes do ambiente. Rodar com: python3 src/test_ambiente.py"""
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dados  # noqa: E402
from ambiente import AmbienteCambio, normalizar, preparar  # noqa: E402

COLUNAS = ["dolar_ret", "vix_dif"]


def df_sintetico():
    # 4 sextas com alvo conhecido (em log-retorno), fatores zerados para isolar a recompensa
    return pd.DataFrame(
        {"dolar_ret": [0, 0, 0, 0], "vix_dif": [0, 0, 0, 0], "alvo": [0.01, -0.02, 0.03, -0.01]},
        index=pd.date_range("2020-01-03", periods=4, freq="W-FRI"),
    )


def teste_recompensa_manual():
    # janela=1 -> primeira decisão na posição 0. Custo 0,1% por troca.
    env = AmbienteCambio(df_sintetico(), COLUNAS, np.zeros(2), np.ones(2), janela=1, custo=0.001)
    env.reset(seed=0)
    # t=0: comprado (+1). alvo=1,0% -> recompensa = 1,0 − custo 0,1 (saiu de 0 para +1)
    _, r, fim, _, info = env.step(2)
    assert math.isclose(r, 0.9) and not fim and info["posicao"] == 1.0
    # t=1: continua comprado. alvo=-2,0% -> recompensa = -2,0, sem custo
    _, r, _, _, _ = env.step(2)
    assert math.isclose(r, -2.0)
    # t=2: vai para vendido (-1). alvo=3,0% -> recompensa = -3,0 − custo 0,2 (de +1 para -1)
    _, r, _, _, _ = env.step(0)
    assert math.isclose(r, -3.2)
    # t=3: fora (0). alvo=-1,0% -> recompensa = 0 − custo 0,1 (de -1 para 0)
    _, r, fim, _, _ = env.step(1)
    assert math.isclose(r, -0.1) and fim


def teste_alvo_bate_com_dolar_real():
    tabela = dados.montar()
    f = preparar(tabela)
    dolar = tabela["dolar"]
    sexta = f.index[len(f) // 2]
    pos = tabela.index.get_loc(sexta)
    esperado = math.log(dolar.iloc[pos + 1] / dolar.iloc[pos])
    assert math.isclose(f.loc[sexta, "alvo"], esperado, rel_tol=1e-9)


def teste_sem_vazamento_na_normalizacao():
    f = preparar(dados.montar())
    metade = len(f) // 2
    media, desvio = normalizar(f.iloc[:metade], COLUNAS)
    assert np.allclose(media, f.iloc[:metade][COLUNAS].mean().values)


def teste_gymnasium_api():
    f = preparar(dados.montar())
    treino = f.iloc[: len(f) // 2]
    media, desvio = normalizar(treino, COLUNAS)
    env = AmbienteCambio(treino, COLUNAS, media, desvio, janela=12)
    check_env(env, skip_render_check=True)


LOG = Path(__file__).resolve().parent.parent / "saidas" / "testes.log"


def registrar(linha):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(linha + "\n")


if __name__ == "__main__":
    # cada execução acrescenta uma linha por teste em saidas/testes.log
    falhas = 0
    for nome, func in list(globals().items()):
        if not (nome.startswith("teste_") and callable(func)):
            continue
        inicio = time.time()
        try:
            func()
            resultado = "ok"
        except Exception as erro:  # registra e segue para os outros testes
            falhas += 1
            resultado = f"FALHOU ({type(erro).__name__}: {erro})"
        duracao = time.time() - inicio
        linha = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {nome} | {resultado} | {duracao:.2f}s"
        registrar(linha)
        print(linha)
    print(f"{falhas} falha(s). Registro em {LOG}")
    sys.exit(1 if falhas else 0)
