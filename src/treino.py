"""Treina o agente PPO no período de treino, avalia em validação e teste, e grava os resultados.

Acompanhar o treino ao vivo:  tensorboard --logdir saidas/tensorboard
Resultados:                   saidas/resultados.md
"""
import sys
from pathlib import Path

from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ambiente as amb  # noqa: E402
import avaliacao  # noqa: E402
import dados  # noqa: E402

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"
JANELA = 12
CUSTO = 0.001
PASSOS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000


def main():
    f = amb.preparar(dados.montar())
    treino, validacao, teste = amb.dividir(f)
    media, desvio = amb.normalizar(treino, amb.COLUNAS)  # só do treino
    env = amb.AmbienteCambio(treino, amb.COLUNAS, media, desvio, janela=JANELA, custo=CUSTO)

    modelo = PPO(
        "MlpPolicy",
        env,
        seed=0,
        n_steps=512,
        verbose=0,
        tensorboard_log=str(SAIDAS / "tensorboard"),
    )
    modelo.learn(total_timesteps=PASSOS, tb_log_name="ppo", progress_bar=False)
    modelo.save(SAIDAS / "modelo_ppo")

    secoes = {
        f"Validação ({validacao.index.min():%Y-%m} a {validacao.index.max():%Y-%m})":
            avaliacao.avaliar(modelo, validacao, media, desvio, JANELA, CUSTO),
        f"Teste ({teste.index.min():%Y-%m} a {teste.index.max():%Y-%m})":
            avaliacao.avaliar(modelo, teste, media, desvio, JANELA, CUSTO),
    }
    caminho = avaliacao.escrever(secoes, JANELA, CUSTO)
    print("passos:", PASSOS, "| resultados ->", caminho)
    for titulo, res in secoes.items():
        print(titulo)
        print(avaliacao.tabela(res))


if __name__ == "__main__":
    main()
