# agente_rl_preditivo

Agente de aprendizado por reforço para prever a direção do dólar (USD/BRL) com horizonte semanal, usando fatores externos.

## Como reproduzir

Requisitos: Python 3 com `pandas`, `numpy`, `gymnasium`, `stable-baselines3`, `scikit-learn`, `tensorboard`.

Os dados e os resultados não estão no repositório (pastas `dados/` e `saidas/`). Para gerar tudo:

```
python3 src/coleta.py     # baixa as séries do Banco Central e do FRED para dados/
python3 src/dados.py      # alinha tudo por sexta-feira em dados/semanal.csv
python3 src/test_ambiente.py
python3 src/treino.py     # treina o PPO e grava saidas/resultados.md
```

As fontes são públicas e não exigem chave.

## Estado atual

**Pronto:**
- Estrutura de pastas criada (`src/`, `dados/`, `docs/`, `saidas/`).
- Coleta (`src/coleta.py`), de 2000 até hoje, em `dados/*.csv`:
  - Banco Central (API pública, em blocos de 10 anos): dólar venda (1), Selic over (11), Selic meta (432), IPCA (433). O MCP `bcb-sgs` só devolve os últimos 100 valores, por isso não foi usado para o histórico.
  - FRED (CSV público, sem chave): VIX (`VIXCLS`), Treasury 10 anos (`DGS10`), Fed funds (`DFF`), índice amplo do dólar (`DTWEXBGS`).

**Decisões tomadas e o porquê:**
- Horizonte semanal (antes era diário, trocado por ser mais tolerante ao ruído). Alvo: direção do retorno da sexta-feira à sexta-feira seguinte. Expectativa ainda modesta de acerto; o critério de sucesso é bater os baselines fora da amostra, líquido de custos.
- Dados semanais são poucos: cerca de 52 observações por ano. Com 15 a 20 anos de histórico, sobram algumas centenas de passos de treino. Isso limita a complexidade do agente.
- Fatores externos iniciais: Selic, IPCA, juros americanos, VIX e DXY. Poucos fatores para reduzir superajuste e permitir teste de ablação (com e sem fatores).
- Fatores só entram com a data de divulgação, não a de referência (evita vazamento do futuro). IPCA é mensal, então entra defasado até a divulgação. Séries diárias são agregadas na sexta-feira.
- Separação temporal: treino, validação e teste em períodos cronológicos. Teste usado uma única vez no fim. Sem embaralhar.
- Baselines obrigatórios: repetir o último valor, média móvel e regressão simples.

- Alinhamento semanal (`src/dados.py`) gera `dados/semanal.csv`: 1.407 sextas desde 2000-01-07, uma linha por sexta. Séries diárias pegam o último valor até a sexta. IPCA fica disponível a partir do dia 11 do mês seguinte à referência, porque o IBGE divulga por volta do dia 9 ou 10 (confirmado nas datas de 2026 do calendário do IBGE, 09/01 e 10/02).
- DXY: usar o índice amplo do dólar (`DTWEXBGS`) como proxy, a partir de 2006. Antes disso a coluna fica vazia, e o treino usa só as semanas completas (cerca de 1.100).
- Alvo: `alvo_sobe` (1 se o dólar sobe na semana seguinte) e `alvo_retorno` (log-retorno semanal). A última sexta não tem alvo.

- Ambiente de RL (`src/ambiente.py`, Gymnasium): ações comprado/fora/vendido, janela N = 12 semanas, recompensa = posição × retorno semanal − custo por troca (0,1% como padrão). Fatores em variação, normalizados só com dados de treino. Testes em `src/test_ambiente.py`, que checam recompensa calculada à mão e a API do Gymnasium.

- Cortes por data (`src/ambiente.py`, `dividir`): treino até 2016, validação 2017 a 2020, teste de 2021 em diante. Usei essa proposta como padrão; pode ser alterada antes de qualquer conclusão.
- Treino (`src/treino.py`): PPO do Stable-Baselines3, 200 mil passos, semente fixa. Avaliação em `src/avaliacao.py` contra três baselines (fora sempre, comprado sempre, vendido sempre), com a mesma recompensa.
- Acompanhamento:
  - Testes do código: cada execução acrescenta uma linha em `saidas/testes.log`.
  - Treino ao vivo: `tensorboard --logdir saidas/tensorboard`.
  - Resultados: `saidas/resultados.md`, atualizado a cada rodada de `treino.py`.

**Primeiro resultado (200 mil passos, custo 0,1%, janela 12):** o agente não supera os baselines.
- Validação: retorno −53% contra +51% de comprado sempre e 0% de fora sempre. Fez 95 trocas.
- Teste: retorno −20% contra +3% de comprado sempre e 0% de fora sempre. Fez 142 trocas.
- Ele troca de posição demais, mesmo com custo. Isso indica que aprendeu ruído, não sinal. [Provável]
- Esse resultado não foi usado para ajustar nada. Ajustar os parâmetros olhando o teste contaminaria a avaliação.

**Investigação na validação (`src/investigacao.py`, `saidas/investigacao_validacao.md`):** 12 combinações de janela (4, 12, 26), custo (0,1% e 0,3%) e semente (0 e 1), 100 mil passos cada. O teste não foi usado.
- A variação entre sementes é maior que o efeito de qualquer parâmetro. Mesma configuração (janela 4, custo 0,1%) deu −28% e −52%. Os resultados são dominados por ruído.
- Nenhuma configuração foi consistentemente positiva. A única que ficou acima de zero nas duas sementes foi janela 26 com custo 0,1% (+3% e +6%). Evidência fraca.
- Custo mais alto não reduz a rotatividade: com 0,3% ainda há 50 a 120 trocas. O agente não está aprendendo a evitar trocas caras.
- Acerto de direção quando está posicionado ficou entre 41% e 51%.

**Diagnóstico sem RL (`src/diagnostico_sinal.py`):** regressão logística com os mesmos fatores, prevendo alta da semana seguinte. Treino 57,4%, validação 49,5%. Na validação, a regra "sempre sobe" acerta 55,8%, porque o dólar subiu mais semanas do que caiu. Ou seja, o modelo simples também não encontra sinal fora da amostra. [Provável]

Leitura: o problema mais provável é que esses fatores, no horizonte semanal, não contêm informação suficiente para prever a direção. O RL não resolve isso sozinho. O "+50%" de comprado sempre na validação vem de uma tendência de alta do período, não de previsão.

**Análise de fatores e baseline na validação (`src/analise_fatores.py`, `saidas/analise_fatores_validacao.md`):**
- Fatores isolados: nenhum tem acerto estável. Na validação ficam entre 44% e 54%, e o sentido muda entre treino e validação. A ablação (todos menos um) também não aponta fator essencial. Conclusão: não há sinal claro nos fatores atuais.
- Média móvel do dólar (N = 26 semanas, escolhido no treino): retorno +7,2%, maior queda 26,8%, 15 trocas. Supera o agente (−53%) e "fora sempre" (0%), mas fica muito abaixo de "comprado sempre" (+50,7%), que se beneficia da tendência de alta de 2017 a 2020.
- Limite dessa leitura: a validação é um único período de 4 anos com tendência forte. Uma conclusão mais segura exige avaliar em vários períodos (walk-forward), o que ainda não foi feito.

**Decisões mantidas:** horizonte semanal e fatores atuais (não mudamos por enquanto). Teste ainda não usado.

**Walk-forward 2010 a 2020 (`src/walkforward.py`, `saidas/walkforward_validacao.md`):** para cada ano, treino até o ano anterior e avaliação no ano. Teste (2021 em diante) não usado.
- Agente (média de 2 sementes): −1,9% por ano; positivo em 5 de 11 anos.
- Média móvel (N escolhido no treino de cada ano): +4,9% por ano; positiva em 8 de 11 anos. O N foi 26 na maioria dos anos.
- Comprado sempre: +7,0% por ano; positivo em 9 de 11 anos.
- Agente superou a média móvel em 4 de 11 anos.
- Leitura: o agente não mostra habilidade. A média móvel e o comprado sempre ganham principalmente da tendência de alta do dólar nesse período; a média móvel não bate o comprado sempre, então nem a regra simples mostra um ganho além da tendência. [Provável]

**Status: encerrado nesta forma.** Decisão de 2026-12-27: não há evidência de que o agente de RL, com horizonte semanal e os fatores atuais (Selic, IPCA, juros americanos, VIX, dólar amplo), preveja a direção do dólar melhor que as regras simples. O teste de 2021 em diante não foi usado e não será usado para esta configuração.

**Se o projeto for retomado:** outro alvo (ex.: horizonte mensal ou só operar em movimentos grandes), ou outros fatores, sempre com walk-forward antes de qualquer uso do teste. Os scripts `src/analise_fatores.py` e `src/walkforward.py` servem de base.

**Nota técnica:** a logística emitiu avisos de divisão por zero e overflow durante o ajuste, mas os coeficientes e as previsões saíram finitos e os valores normalizados não têm infinitos. Não investiguei a causa do aviso até agora.

**Data da última atualização:** 2026-12-27 (fatores isolados e média móvel avaliados na validação; decisões de horizonte e fatores mantidas)
