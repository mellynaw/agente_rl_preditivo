"""Coleta séries do SGS do Banco Central (API pública) e salva em dados/ como CSV.

Séries: 1 = dólar venda (diário), 11 = Selic over diária, 432 = Selic meta, 433 = IPCA mensal.
A API limita cada consulta a 10 anos para séries diárias, então baixamos em blocos.
"""
import csv
import json
import urllib.request
from datetime import date
from pathlib import Path

BASE = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados?formato=json&dataInicial={ini}&dataFinal={fim}"
SERIES = {"dolar": 1, "selic_over": 11, "selic_meta": 432, "ipca": 433}
INICIO = date(2000, 1, 1)
DESTINO = Path(__file__).resolve().parent.parent / "dados"


def baixar_bloco(codigo, ini, fim):
    url = BASE.format(codigo=codigo, ini=ini.strftime("%d/%m/%Y"), fim=fim.strftime("%d/%m/%Y"))
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def baixar_serie(codigo, inicio=INICIO, fim=None):
    fim = fim or date.today()
    linhas = []
    ano = inicio.year
    while ano <= fim.year:
        ini = max(date(ano, 1, 1), inicio)
        fim_bloco = min(date(ano + 9, 12, 31), fim)
        linhas += baixar_bloco(codigo, ini, fim_bloco)
        ano += 10
    return linhas


def salvar(nome, linhas):
    DESTINO.mkdir(parents=True, exist_ok=True)
    caminho = DESTINO / f"{nome}.csv"
    with caminho.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["data", "valor"])
        for item in linhas:
            w.writerow([item["data"], item["valor"]])
    return caminho


FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={serie}"
# VIX (CBOE), Treasury 10 anos, Fed funds e índice amplo do dólar (proxy do DXY, que não está no FRED).
FRED_SERIES = {"vix": "VIXCLS", "treasury10y": "DGS10", "fed_funds": "DFF", "dolar_amplo": "DTWEXBGS"}


def baixar_fred(serie):
    # Devolve linhas no mesmo formato do SGS, para salvar com a mesma função.
    with urllib.request.urlopen(FRED.format(serie=serie), timeout=60) as resp:
        texto = resp.read().decode("utf-8").splitlines()
    linhas = []
    for linha in texto[1:]:
        data, valor = linha.split(",")
        if valor == ".":  # FRED usa "." para dias sem valor
            continue
        ano, mes, dia = data.split("-")
        linhas.append({"data": f"{dia}/{mes}/{ano}", "valor": valor})
    return linhas


if __name__ == "__main__":
    for nome, codigo in SERIES.items():
        linhas = baixar_serie(codigo)
        print(nome, len(linhas), "linhas ->", salvar(nome, linhas))
    for nome, serie in FRED_SERIES.items():
        linhas = [l for l in baixar_fred(serie) if l["data"][6:] >= "2000"]
        print(nome, len(linhas), "linhas ->", salvar(nome, linhas))
