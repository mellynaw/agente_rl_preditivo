"""Alinha as séries de dados/ em uma tabela semanal (uma linha por sexta-feira).

Regras para evitar vazamento do futuro:
- Séries diárias: vale o último valor até a sexta-feira (inclusive).
- IPCA (mensal, referência no dia 1): só fica disponível a partir do dia 11 do mês seguinte,
  porque o IBGE costuma divulgar por volta do dia 9 ou 10 (conferido no calendário de 2026).
- Alvo: retorno logarítmico do dólar da sexta seguinte em relação à sexta atual.
  Não entra como fator; só serve para treino e avaliação.

Dolar amplo (DTWEXBGS) começa em 2006: antes disso a coluna fica vazia (decisão registrada no README).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DADOS = Path(__file__).resolve().parent.parent / "dados"
DIARIAS = ["dolar", "selic_over", "selic_meta", "fed_funds", "treasury10y", "vix", "dolar_amplo"]


def ler(nome):
    df = pd.read_csv(DADOS / f"{nome}.csv", dtype=str)
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    return df.dropna().sort_values("data").set_index("data")["valor"]


def ler_ipca():
    s = ler("ipca")
    # referência no dia 1 do mês M -> disponível no dia 11 do mês M+1
    s.index = s.index + pd.DateOffset(months=1) + pd.Timedelta(days=10)
    return s


def valor_na_data(serie, datas):
    # último valor conhecido até cada data (ffill sobre a união dos índices)
    return serie.reindex(serie.index.union(datas)).sort_index().ffill().reindex(datas)


def montar():
    dolar = ler("dolar")
    sextas = pd.date_range("2000-01-07", dolar.index.max(), freq="W-FRI")
    tabela = pd.DataFrame(index=sextas)
    for nome in DIARIAS:
        tabela[nome] = valor_na_data(ler(nome), sextas)
    tabela["ipca"] = valor_na_data(ler_ipca(), sextas)
    tabela["alvo_retorno"] = np.log(tabela["dolar"].shift(-1) / tabela["dolar"])
    tabela["alvo_sobe"] = (tabela["alvo_retorno"] > 0).astype(float).where(tabela["alvo_retorno"].notna())
    tabela.index.name = "sexta"
    return tabela


if __name__ == "__main__":
    t = montar()
    saida = DADOS / "semanal.csv"
    t.to_csv(saida)
    print("linhas:", len(t), "->", saida)
    print("valores ausentes por coluna:")
    print(t.isna().sum().to_string())
    print("primeira sexta sem nenhum ausente:", t.dropna().index.min().date())
