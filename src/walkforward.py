"""Walk-forward dentro do histórico ANTES do teste (até 2020). O teste de 2021 em diante não é usado.

Para cada ano Y de 2010 a 2020: treina com tudo até Y-1 e avalia no ano Y.
Compara o agente (PPO, duas sementes) com a média móvel (N escolhido no treino de cada ano) e com os baselines fixos.
Saída: saidas/walkforward_validacao.md
"""
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ambiente as amb  # noqa: E402
import analise_fatores as af  # noqa: E402
import avaliacao  # noqa: E402
import dados  # noqa: E402

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"
ANOS = range(2010, 2021)
SEMENTES = [0, 1]
JANELA = 12
CUSTO = 0.001
PASSOS = 100_000


def treinar(treino, semente):
    media, desvio = amb.normalizar(treino, amb.COLUNAS)
    env = amb.AmbienteCambio(treino, amb.COLUNAS, media, desvio, janela=JANELA, custo=CUSTO)
    modelo = PPO("MlpPolicy", env, seed=semente, n_steps=512, verbose=0)
    modelo.learn(total_timesteps=PASSOS, progress_bar=False)
    return modelo, media, desvio


def media_movel_no_ano(tabela, treino, fold):
    melhor_n, melhor_ret = None, -np.inf
    for k in af.JANELAS_MM:
        pos = af.media_movel(tabela, k, treino.index).values
        ret = float(af.simular_regra(pos, treino["alvo"].values * 100).sum())
        if ret > melhor_ret:
            melhor_n, melhor_ret = k, ret
    pos = af.media_movel(tabela, melhor_n, fold.index).values[JANELA - 1:]
    alvos = fold["alvo"].values[JANELA - 1:] * 100
    return avaliacao.metricas(af.simular_regra(pos, alvos), pos, alvos), melhor_n


def main():
    warnings.filterwarnings("ignore")
    tabela = dados.montar()
    f = amb.preparar(tabela)
    linhas = [
        "# Walk-forward (2010 a 2020, antes do teste)",
        f"Gerado em {datetime.now():%Y-%m-%d %H:%M}. Passos = {PASSOS}, janela = {JANELA}, custo = {CUSTO * 100:.1f}%. Teste (2021 em diante) não utilizado.",
        "",
        "| Ano | Agente s0 (%) | Agente s1 (%) | Média móvel (%) [N] | Comprado sempre (%) | Fora sempre (%) | Vendido sempre (%) |",
        "|---|---|---|---|---|---|---|",
    ]
    resumo = {"agente": [], "mm": [], "comprado": []}
    for ano in ANOS:
        treino = f.loc[: f"{ano - 1}-12-31"]
        fold = f.loc[f"{ano}-01-01": f"{ano}-12-31"]
        agentes = []
        base = None
        for s in SEMENTES:
            modelo, media, desvio = treinar(treino, s)
            res = avaliacao.avaliar(modelo, fold, media, desvio, JANELA, CUSTO)
            agentes.append(res["Agente (PPO)"]["retorno"])
            base = res
        mm, n = media_movel_no_ano(tabela, treino, fold)
        resumo["agente"].append(np.mean(agentes))
        resumo["mm"].append(mm["retorno"])
        resumo["comprado"].append(base["Comprado sempre"]["retorno"])
        linha = (f"| {ano} | {agentes[0]:.2f} | {agentes[1]:.2f} | {mm['retorno']:.2f} [{n}] | "
                 f"{base['Comprado sempre']['retorno']:.2f} | {base['Fora sempre']['retorno']:.2f} | "
                 f"{base['Vendido sempre']['retorno']:.2f} |")
        linhas.append(linha)
        print(linha, flush=True)

    ag, mm, cp = (np.array(resumo[k]) for k in ("agente", "mm", "comprado"))
    linhas += [
        "",
        "## Resumo (média dos anos)",
        f"- Agente (média das sementes): {ag.mean():.2f}% por ano; acima de 0 em {(ag > 0).sum()} de {len(ag)} anos.",
        f"- Média móvel: {mm.mean():.2f}% por ano; acima de 0 em {(mm > 0).sum()} de {len(mm)} anos.",
        f"- Comprado sempre: {cp.mean():.2f}% por ano; acima de 0 em {(cp > 0).sum()} de {len(cp)} anos.",
        f"- Anos em que o agente superou a média móvel: {(ag > mm).sum()} de {len(ag)}.",
    ]
    SAIDAS.mkdir(parents=True, exist_ok=True)
    caminho = SAIDAS / "walkforward_validacao.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("\n".join(linhas[-5:]))
    print("->", caminho)


if __name__ == "__main__":
    main()
