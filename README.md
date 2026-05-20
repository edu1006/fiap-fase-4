# StockPulse DAL — Tech Challenge Fase 4

Previsão do preço de fechamento da ação **DAL** (Delta Air Lines) com **LSTM**, **API FastAPI** e **métricas Prometheus**.

> Evolução natural da [Fase 3](https://github.com/edu1006/tech-challenge-fase3) (risco operacional em aviação com ML tabular) para séries temporais e deploy.

## Resultados com dados reais

Treinado em 2106 dias úteis (2018-01-02 → 2026-05-19):

| Métrica | Valor |
|---------|-------|
| MAE     | 1.47 USD |
| RMSE    | 1.96 USD |
| **MAPE**| **2.61%** (meta do plano: < 5–8%) |
| Latência `/predict` | ~150 ms (p100) |

## Estrutura

```
fiap-fase-4/
├── src/
│   ├── config.py                # symbol=DAL, window=60, horizon=1
│   ├── data/{fetch,preprocess}.py
│   ├── model/{lstm,train,evaluate}.py
│   ├── serving/{app,schemas,inference}.py    # FastAPI
│   └── monitoring/metrics.py                  # Prometheus
├── scripts/{download_data,train,evaluate}.py
├── tests/integration/                         # 38 testes cobrindo req 1-5
├── artifacts/                                 # model.keras + scaler.pkl (gitignored)
├── data/raw/                                  # CSV bruto (gitignored)
├── Dockerfile + docker-compose.yml
└── requirements.txt
```

## Requisitos

- Python 3.9+ (recomendado **3.11 arm64** no Apple Silicon)
- Docker (opcional, para entrega containerizada)

> **Apple Silicon**: use Python arm64 nativo. Python x86_64 (Rosetta) quebra TensorFlow/JAX.

## Quickstart

```bash
# 1. ambiente
arch -arm64 python3 -m venv .venv      # macOS arm64
# ou: python3 -m venv .venv             # Linux/x86
source .venv/bin/activate
pip install -r requirements.txt

# 2. pipeline offline
python scripts/download_data.py        # baixa DAL via yfinance
python scripts/train.py                # treina LSTM, gera artifacts/

# 3. API
uvicorn src.serving.app:app --port 8000
```

## Como validar

### 1. Suíte de testes de integração (38 testes, ~25 s)

Cobre os 5 requisitos do PDF via marcadores:

| Marcador | Requisito do PDF |
|----------|------------------|
| `req1`   | Coleta + pré-processamento (yfinance, janela 60d, `MinMaxScaler`, split temporal 70/15/15) |
| `req2`   | LSTM + métricas MAE/RMSE/MAPE |
| `req3`   | Persistência (`model.keras`, `scaler.pkl`, `config.json`) |
| `req4`   | API REST (`/health`, `/predict`, OpenAPI, validações) |
| `req5`   | Monitoramento (`/metrics` Prometheus, latência, contadores, RAM) |

```bash
# Suíte completa (usa dados sintéticos determinísticos, não precisa de rede)
pytest tests/ -m integration

# Por requisito
pytest -m req1   # ou req2, req3, req4, req5

# Com download yfinance real (precisa de rede)
pytest tests/integration/test_req1_data_pipeline.py -m slow
```

### 2. Validação manual ponta a ponta com dados reais

```bash
# Pipeline offline (gera artifacts/)
python scripts/download_data.py
python scripts/train.py
# Esperado: MAPE < 5% no test set

# Sobe API
uvicorn src.serving.app:app --port 8000 &

# Health
curl -s http://localhost:8000/health
# {"status":"ok","model_loaded":true,"symbol":"DAL"}

# Predição com os últimos 60 fechamentos reais
python -c "
import pandas as pd, json, urllib.request
df = pd.read_csv('data/raw/dal_history.csv')
payload = json.dumps({'history': df['Close'].tail(60).tolist(), 'symbol': 'DAL'}).encode()
req = urllib.request.Request('http://localhost:8000/predict', data=payload,
                             headers={'Content-Type':'application/json'})
print(urllib.request.urlopen(req).read().decode())
"

# OpenAPI/Swagger
open http://localhost:8000/docs

# Métricas Prometheus
curl -s http://localhost:8000/metrics | grep ^stockpulse_
```

### 3. Cenários de erro esperados na API

| Caso | Status | Onde validar |
|------|--------|--------------|
| Histórico < 60 pontos       | 422 | `test_predict_rejects_short_history` |
| Preço negativo/zero          | 422 | `test_predict_rejects_non_positive_prices` |
| Artefatos ausentes           | 503 | `test_predict_503_without_model` |
| Endpoint inexistente         | 404 | OpenAPI/Swagger |

### 4. Docker

```bash
docker compose up --build
curl http://localhost:8000/health
```

## Limitações honestas

- Previsão de mercado **não é recomendação de investimento**.
- LSTM captura autocorrelação, não eventos exógenos (notícias, petróleo, macro).
- Métricas offline (MAE/RMSE/MAPE) ≠ lucro financeiro.
