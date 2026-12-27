"""Compara o agente com baselines nos períodos de validação e teste.

Gera saidas/resultados.md. Os baselines usam a mesma recompensa do agente (com custo), então a comparação é justa.
"""
from datetime import datetime
from pathlib import Path

import numpy as np

import ambiente as amb

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"
BASELINES = {"Fora sempre": 1, "Comprado sempre": 2, "Vendido sempre": 0}


def simular(env, escolher):
    obs, _ = env.reset()
    recompensas, posicoes, alvos = [], [], []
    fim = False
    while not fim:
        alvos.append(env.alvo[env.t])
        acao = escolher(obs)
        obs, r, fim, _, info = env.step(acao)
        recompensas.append(r)
        posicoes.append(info["posicao"])
    return np.array(recompensas), np.array(posicoes), np.array(alvos)


def metricas(recompensas, posicoes, alvos):
    acum = np.cumsum(recompensas)
    pico = np.maximum.accumulate(np.concatenate([[0.0], acum]))[1:]
    queda = float(np.max(pico - acum)) if len(acum) else 0.0
    ativas = posicoes != 0
    acerto = float(np.mean(np.sign(posicoes[ativas]) == np.sign(alvos[ativas]))) * 100 if ativas.any() else float("nan")
    trocas = int(np.sum(np.diff(np.concatenate([[0.0], posicoes])) != 0))
    return {
        "retorno": float(acum[-1]) if len(acum) else 0.0,
        "queda": queda,
        "acerto": acerto,
        "trocas": trocas,
    }


def avaliar(model, df, media, desvio, janela, custo):
    env = amb.AmbienteCambio(df, amb.COLUNAS, media, desvio, janela=janela, custo=custo)
    resultados = {}
    for nome, pos in BASELINES.items():
        resultados[nome] = metricas(*simular(env, lambda _obs, a=pos: a))
    resultados["Agente (PPO)"] = metricas(*simular(env, lambda obs: int(model.predict(obs, deterministic=True)[0])))
    return resultados


def tabela(resultados):
    linhas = ["| Estratégia | Retorno acumulado (%) | Maior queda (%) | Acerto de direção (%) | Trocas |", "|---|---|---|---|---|"]
    for nome, m in resultados.items():
        acerto = "-" if np.isnan(m["acerto"]) else f"{m['acerto']:.1f}"
        linhas.append(f"| {nome} | {m['retorno']:.2f} | {m['queda']:.2f} | {acerto} | {m['trocas']} |")
    return "\n".join(linhas)


def escrever(secoes, janela, custo, caminho=SAIDAS / "resultados.md"):
    SAIDAS.mkdir(parents=True, exist_ok=True)
    partes = [
        "# Resultados",
        f"Gerado em {datetime.now():%Y-%m-%d %H:%M}. Janela = {janela} semanas, custo = {custo * 100:.2f}% por troca.",
    ]
    for titulo, resultados in secoes.items():
        partes += [f"\n## {titulo}", tabela(resultados)]
    caminho.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return caminho
