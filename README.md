# Predição de Série Temporal com RNN (PyTorch)

Projeto de regressão univariada para prever **temperatura mínima diária** no dataset **Daily Minimum Temperatures — Melbourne (1981–1990)**.

---

## 📦 Dataset (Kaggle)

- **Nome:** *Daily Minimum Temperatures in Melbourne (Australia)*  
- **Origem:** Kaggle (descrição)  
- **Download no notebook:** é feito via CSV público equivalente (mesmo esquema `Date, Temp`) hospedado por Jason Brownlee, para não exigir autenticação Kaggle.  
- **Período:** 1981-01-01 a 1990-12-31  
- **Frequência:** diária

**Colunas**  
- `Date` — data da observação (AAA-MM-DD)  
- `Temp` — temperatura mínima diária (°C)

> Observação: o notebook valida o schema (`Date`, `Temp`), converte `Date` para `datetime64[ns]` e ordena por data.

---

## 🎯 Métrica

**MAE (Mean Absolute Error)** em **°C**  
- **Por quê?** É diretamente interpretável (erro médio em graus), adequado para **regressão** e menos sensível a outliers do que o RMSE.  
- No notebook, o treino ocorre em escala normalizada (z-score) com **MSE**, e a **avaliação** é reportada em **MAE (°C)** ao reverter a normalização.

---

## 🧠 Abordagem / Metodologia

- **Janela deslizante:** `WINDOW = 30` dias → prever o **próximo dia** (many-to-one).  
- **Modelo:** `nn.RNN(hidden=64, num_layers=1)` + camada linear.  
- **Otimização:** `Adam(lr=1e-3)`; **40 épocas**; **clipping de gradiente = 1.0**.  
- **Normalização:** z-score com média e desvio **do conjunto de treino** (evita vazamento).  
- **Split temporal:** 70% treino / 15% validação / 15% teste (sem embaralhar).  
- **Saídas do notebook:**  
  - Log de **MSE (treino)** e **MAE (validação, °C)** por época  
  - **MAE (teste, °C)**  
  - **Gráfico Real vs Predito** no conjunto de teste

---

## 📈 Resultados

- **MAE (validação):** ~**1,85 °C**  
- **MAE (teste):** **1,73 °C**  

**Baselines (teste):**  
- Persistência (“amanhã = hoje”): **2,04 °C**  
- Média móvel (7 dias): **1,96 °C**

> A **RNN supera ambos os baselines**, com ganho de ~0,30 °C vs persistência e ~0,23 °C vs média móvel.

**Leituras qualitativas (do notebook):**  
- Captura bem **sazonalidade** e **tendência**; suaviza **extremos** (subestima picos e superestima vales), padrão de modelos otimizados com MSE.  
- Histograma de erros **centrado próximo de 0**.  
- **MAE por mês:** pior em **setembro (~2,33 °C)** e melhor em **agosto (~1,31 °C)**.  
- Previsão **multi-step (30d)**: trajetória estável que converge para o nível sazonal recente.

---

## 🖼️ Gráficos

Todos são **gerados dentro do notebook**:
- Real vs Predito (teste)  
- Distribuição dos erros (pred − real)  
- MAE por mês  
- Previsão 30 dias à frente (multi-step)

> Se quiser incluir imagens no README, rode as células **opcionais** no final do notebook para salvar as figuras em `figs/` e então use:
>
> ```markdown
> ![Real vs Predito](figs/real_vs_pred.png)
> ![Erros](figs/error_hist.png)
> ![MAE por mês](figs/mae_mes.png)
> ![Previsão 30d](figs/forecast_30d.png)
> ```

---

## ▶️ Como executar

```bash
# Python 3.10+ recomendado
pip install torch pandas numpy matplotlib

# Abrir e rodar o notebook:
# notebooks/andrehutzler_rnn_melbourne_temperature.ipynb
