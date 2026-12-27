"""Ambiente de RL para o dólar com horizonte semanal.

A cada sexta-feira t, o agente escolhe uma posição: -1 (vendido em dólar), 0 (fora) ou +1 (comprado).
Recompensa (em %): posição × variação do dólar até a sexta seguinte − custo × |mudança de posição|.

Ordem de uso: preparar(tabela) -> normalizar(treino) -> AmbienteCambio(treino, colunas, media, desvio).
"""
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

ACOES = np.array([-1.0, 0.0, 1.0])  # índice da ação -> posição

COLUNAS = ["dolar_ret", "amplo_ret", "vix_dif", "treas10_dif", "fed_dif", "selic_meta_dif", "ipca"]
# Cortes por data (combinados no README). Teste é usado só na avaliação final.
FIM_TREINO = "2016-12-31"
FIM_VALIDACAO = "2020-12-31"


def dividir(f):
    treino = f.loc[:FIM_TREINO]
    validacao = f.loc[pd.Timestamp(FIM_TREINO) + pd.Timedelta(days=1) : FIM_VALIDACAO]
    teste = f.loc[pd.Timestamp(FIM_VALIDACAO) + pd.Timedelta(days=1) :]
    return treino, validacao, teste


def preparar(tabela):
    """Transforma a tabela semanal em fatores estacionários (variações), sem olhar o futuro."""
    f = pd.DataFrame(index=tabela.index)
    f["dolar_ret"] = np.log(tabela["dolar"]).diff()
    f["amplo_ret"] = np.log(tabela["dolar_amplo"]).diff()
    f["vix_dif"] = tabela["vix"].diff()
    f["treas10_dif"] = tabela["treasury10y"].diff()
    f["fed_dif"] = tabela["fed_funds"].diff()
    f["selic_meta_dif"] = tabela["selic_meta"].diff()
    f["ipca"] = tabela["ipca"]
    f["alvo"] = tabela["alvo_retorno"]  # log-retorno da semana seguinte, só para recompensa
    return f.dropna()


def normalizar(df_treino, colunas):
    """Média e desvio calculados só no treino, para não vazar estatística do teste."""
    media = df_treino[colunas].mean().values
    desvio = df_treino[colunas].std().values
    return media, desvio


class AmbienteCambio(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, df, colunas, media, desvio, janela=12, custo=0.001):
        super().__init__()
        self.X = ((df[colunas].values - media) / desvio).astype(np.float32)
        self.alvo = df["alvo"].values * 100  # em %
        self.colunas = colunas
        self.janela = janela
        self.custo = custo  # fração: 0.001 = 0,1% por troca de posição
        dim = janela * len(colunas) + 1  # janela de fatores + posição atual
        # limite amplo: entradas normalizadas raramente passam de 10 desvios
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACOES))

    def _obs(self):
        janela = self.X[self.t - self.janela + 1 : self.t + 1].flatten()
        return np.concatenate([janela, [self.pos]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.janela - 1  # primeira sexta com janela completa
        self.pos = 0.0
        return self._obs(), {}

    def step(self, action):
        nova = ACOES[action]
        custo = self.custo * 100 * abs(nova - self.pos)  # em %
        recompensa = nova * self.alvo[self.t] - custo
        self.pos = nova
        self.t += 1
        terminou = self.t >= len(self.X)
        obs = np.zeros(self.observation_space.shape, dtype=np.float32) if terminou else self._obs()
        return obs, float(recompensa), terminou, False, {"posicao": nova, "custo": custo}
