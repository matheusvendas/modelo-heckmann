# Correção de Viés de Seleção de Heckman (`heckman.ipynb`)

Este documento descreve a lógica estatística e a implementação em Python do **Modelo de Seleção Amostral de Heckman em 2 Etapas** (*Heckman Two-Step*) contida no notebook [`heckman.ipynb`](./heckman.ipynb), aplicada a um cenário didático de campanha de CRM no varejo farmacêutico.

---

## 1. Lógica do Processo

Em problemas reais de negócio, muitas vezes queremos estimar um valor contínuo (como o **ticket médio** gasto), mas **só observamos esse valor para quem decidiu comprar** (`comprou = 1`). Quem não comprou (`comprou = 0`) aparece sem registro de gasto (`NaN`).

O problema é que **quem compra não é um subconjunto aleatório da base**:
- Clientes com alta propensão observável (ex.: moram perto da farmácia e receberam um cupom alto) compram facilmente, mesmo sem nenhuma necessidade extraordinária.
- Clientes com baixa propensão observável (ex.: moram longe e receberam cupom baixo) raramente compram — e, quando compram, geralmente foram motivados por um **fator não observado forte** (como uma urgência médica), que também eleva o valor gasto.

Se rodarmos uma regressão linear comum (OLS) apenas em quem comprou, esse fator oculto se mistura às variáveis explicativas e **achata/distorce os coeficientes** (*viés de seleção amostral*).

O método de Heckman corrige esse viés tratando o filtro invisível da compra como uma variável omitida, em dois passos:

1. **Etapa 1 — Equação de Seleção (Probit):**
   Usa **toda a base** (`comprou = 0` e `comprou = 1`) para modelar a decisão de compra via distribuição Normal padrão acumulada ($\Phi$):
   $$P(\text{comprou}_i = 1 \mid Z_i) = \Phi(Z_i \gamma)$$
   Do modelo ajustado, extrai-se o índice linear $\hat{z}_i = Z_i \hat{\gamma}$ (posição horizontal de cada cliente na curva Normal) e calcula-se a **Razão Inversa de Mills** ($\lambda_i$):
   $$\lambda_i = \frac{\phi(\hat{z}_i)}{\Phi(\hat{z}_i)}$$
   onde $\phi$ é a densidade (altura da curva Normal) e $\Phi$ é a probabilidade acumulada. Intuitivamente, $\lambda_i$ funciona como um **"índice de surpresa"**:
   - **Compradores óbvios** ($\hat{z}_i$ alto e positivo) têm $\lambda_i \approx 0$.
   - **Compradores improváveis / "unicórnios"** ($\hat{z}_i$ baixo ou negativo, mas que compraram) têm $\lambda_i$ alto, quantificando o peso do choque não observado que os trouxe para a loja.

2. **Etapa 2 — Equação de Resultado (OLS com `mills`):**
   Filtra-se apenas quem comprou (`comprou = 1`) e estima-se uma regressão linear incluindo a Razão Inversa de Mills como regressor adicional:
   $$\text{ticket\_medio}_i = \beta_0 + \beta_1 \,\text{desconto\_cupom}_i + \theta \,\lambda_i + \varepsilon_i$$
   A variável `mills` ($\lambda_i$) absorve o efeito do fator oculto de seleção, permitindo estimar o efeito limpo ($\beta_1$) do cupom sobre o ticket médio.

> **Restrição de exclusão:** para o modelo identificar bem a seleção sem depender apenas da não-linearidade da curva Normal, recomenda-se incluir na Etapa 1 ao menos uma variável que afete a **decisão de comprar**, mas não afete diretamente o **valor gasto** após entrar na loja. Neste exemplo, esse papel é cumprido por `distancia_loja_km`.

---

## 2. Estrutura do Código (`heckman.ipynb`)

O notebook está organizado em células didáticas independentes para apresentação em aula:

### 2.1 Construção da Base (`data` — 20 clientes)
Cria um `DataFrame` com **20 clientes** da campanha de CRM (13 compradores e 7 não-compradores) contendo:
- `distancia_loja_km`: distância do cliente até a loja física (de `0.5` a `12.0` km).
- `desconto_cupom`: valor/percentual do cupom recebido (`10`, `15`, `20` ou `25`).
- `comprou`: indicador binário (`1` = realizou compra, `0` = não comprou).
- `ticket_medio`: valor gasto na compra (`NaN` para os 7 clientes com `comprou == 0`).

A base inclui sobreposição realista entre compradores e não-compradores, destacando **3 compradores improváveis ("unicórnios")** que moram longe (`9.0` a `10.5 km`), receberam cupons baixos (`10` ou `15`), mas ainda assim compraram com tickets altos (`175` a `190`).

### 2.2 Etapa 1 — Modelo Probit e Cálculo de `mills`
```python
X_sel = add_constant(data[['distancia_loja_km', 'desconto_cupom']])
probit_model = Probit(data['comprou'], X_sel).fit(disp=0)

data['z_probit'] = probit_model.fittedvalues
data['prob_compra'] = norm.cdf(data['z_probit'])
data['mills'] = np.where(
    data['comprou'] == 1,
    norm.pdf(data['z_probit']) / norm.cdf(data['z_probit']),
    np.nan
)
```
- `Probit(data['comprou'], X_sel).fit(disp=0)` estima os parâmetros $\hat{\gamma}$ por Máxima Verossimilhança na base completa (`N = 20`).
- `probit_model.fittedvalues` retorna o **preditor linear** $\hat{z} = Z\hat{\gamma}$ (importante: `predict()` padrão do `statsmodels` devolveria $\Phi(\hat{z})$, o que aplicaria a Normal acumulada duas vezes se passado a `norm.cdf`).
- A célula exibe a tabela dos compradores ordenada por `mills` decrescente, evidenciando os "unicórnios" no topo e os compradores esperados próximos de `0`.

### 2.3 Etapa 2 — Comparação: OLS Sem Mills vs. OLS Com Mills
```python
reg_data = data[data['comprou'] == 1].copy()
y_reg = reg_data['ticket_medio']

ols_sem_mills = sm.OLS(y_reg, add_constant(reg_data[['desconto_cupom']])).fit()
ols_com_mills = sm.OLS(y_reg, add_constant(reg_data[['desconto_cupom', 'mills']])).fit()
```
- Restringe a amostra aos compradores (`N = 13`), retira `distancia_loja_km` (restrição de exclusão) e compara diretamente a regressão ingênua (`ols_sem_mills`) com a regressão corrigida (`ols_com_mills`) através da tabela `tabela_comparacao` e dos dois `.summary()`.

### 2.4 Visualização Comparativa (Scatter Duplo)
A última célula gera dois gráficos lado a lado:
1. **`Desconto do Cupom × Ticket Médio`:** mostra os compradores esperados vs. os "unicórnios" (destacados com seus valores de `mills`) e compara a reta achatada do **OLS Sem Mills** com as retas corrigidas do **Heckman**.
2. **`Ticket Real × Ticket Previsto`:** compara o scatter de aderência dos dois modelos em torno da diagonal ideal de $45^\circ$.

---

## 3. O Que Observar nos Resultados

- **OLS Sem Mills (Ingênuo):** os 3 clientes distantes ("unicórnios") com cupons baixos (`10` e `15`) e gastos altos (`175`–`190`) puxam a reta para cima na esquerda, **achatando a inclinação de `desconto_cupom` para `~3.46`** (com baixo poder explicativo, `R² ≈ 0.256`).
- **OLS Com Mills (Heckman):** o termo `mills` (positivo e estatisticamente significativo) absorve o choque não observado de urgência desses compradores improváveis, **recuperando o verdadeiro efeito marginal do cupom** (mais que o dobro da inclinação ingênua) e elevando drasticamente o `R²`.

> **Nota técnica:** embora a base de 20 linhas tenha foco didático para permitir inspeção visual de cada ponto, ela já conta com 13 compradores observados (evitando alertas de amostra mínima nos testes de resíduos do `statsmodels`). Em aplicações reais com grandes volumes, como `mills` é estimado no 1º estágio, recomenda-se calcular erros-padrão via *bootstrap* ou estimação conjunta por Máxima Verossimilhança para inferência exata de p-valores na Etapa 2.

---

## 4. Requisitos e Execução

Certifique-se de ter as bibliotecas instaladas no seu ambiente virtual (`venv`):

```bash
pip install pandas numpy scipy statsmodels matplotlib jupyter
```

Depois, abra o arquivo `heckman.ipynb` no VS Code ou Jupyter Lab/Notebook e execute todas as células (**Run All**).
