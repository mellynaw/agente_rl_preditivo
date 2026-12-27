"""Investiga a alta rotatividade do agente usando SOMENTE o período de validação.

Varre janela, custo e semente. O período de teste não é tocado aqui.
Saída: saidas/investigacao_validacao.md
"""
import itertools
import sys
from datetime import datetime
from pathlib import Path

from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ambiente as amb  # noqa: E402
import avaliacao  # noqa: E402
import dados  # noqa: E402

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"
PASSOS = 100_000
JANELAS = [4, 12, 26]
CUSTOS = [0.001, 0.003]
SEMENTES = [0, 1]


def rodar(treino, validacao, janela, custo, semente):
    media, desvio = amb.normalizar(treino, amb.COLUNAS)
    env = amb.AmbienteCambio(treino, amb.COLUNAS, media, desvio, janela=janela, custo=custo)
    modelo = PPO("MlpPolicy", env, seed=semente, n_steps=512, verbose=0)
    modelo.learn(total_timesteps=PASSOS, progress_bar=False)
    # só validação
    return avaliacao.avaliar(modelo, validacao, media, desvio, janela, custo)["Agente (PPO)"]


def main():
    f = amb.preparar(dados.montar())
    treino, validacao, _ = amb.dividir(f)
    linhas = [
        f"# Investigação na validação ({validacao.index.min():%Y-%m} a {validacao.index.max():%Y-%m})",
        f"Gerado em {datetime.now():%Y-%m-%d %H:%M}. Passos = {PASSOS}. Teste não utilizado.",
        "",
        "| Janela | Custo (%) | Semente | Retorno (%) | Maior queda (%) | Acerto (%) | Trocas |",
        "|---|---|---|---|---|---|---|",
    ]
    for janela, custo, semente in itertools.product(JANELAS, CUSTOS, SEMENTES):
        m = rodar(treino, validacao, janela, custo, semente)
        acerto = "-" if m["acerto"] != m["acerto"] else f"{m['acerto']:.1f}"
        linha = f"| {janela} | {custo * 100:.1f} | {semente} | {m['retorno']:.2f} | {m['queda']:.2f} | {acerto} | {m['trocas']} |"
        linhas.append(linha)
        print(linha, flush=True)
    SAIDAS.mkdir(parents=True, exist_ok=True)
    caminho = SAIDAS / "investigacao_validacao.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("->", caminho)


if __name__ == "__main__":
    main()
