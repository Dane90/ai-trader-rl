# AI Trader RL (Minervini-shaped)

Binance 데이터로 학습하는 강화학습 트레이더. 보상함수에 Minervini Trend Template / RS / VCP를 반영.

## 설치
```bash
conda create -n rltrader python=3.10 -y
conda activate rltrader
pip install -r requirements.txt
```

## 데이터 수집
```bash
python -m ai_trader.data.collector --symbol BTC/USDT --tf 1h --since 2024-01-01T00:00:00Z --use_futures --fetch_funding --save_csv data/btcusdt_1h.csv
```

## 학습
```bash
python -m ai_trader.train --config configs/btcusdt_1h_minervini.yaml
```

## 백테스트
```bash
python -m ai_trader.backtest --config configs/btcusdt_1h_minervini.yaml
python ai_trader/rule_based_backtest.py --config configs/btcusdt_1m_scalping.yaml

```

## 페이퍼/라이브 트레이딩
```bash
python -m ai_trader.trade --config configs/btcusdt_1h_minervini.yaml
```
## Streamlit 실행
```bash
streamlit run streamlit_app.py
```

## 아이디어

---

# 왜 Minervini 보상 설계가 “말이 되나?”
네. Minervini는 **강한 추세 + 수축 후 돌파**를 핵심으로 봅니다. RL이 **그 상황에서 롱을 유지/추가**하면 보상(+), 그 외 환경에서 무리한 롱은 페널티(–)를 주면, 정책이 자연스럽게 **트렌드/수축/돌파 친화적**으로 수렴합니다.  
또한 Perp에서는 **펀딩비/비용/슬리피지**를 꼭 보상에 포함해 “백테스트-실거래 괴리”를 줄였습니다.

---

# 실행 순서(빠른 스타트)
1) `.env` 만들기 → 바이낸스 키(없어도 페이퍼 가능)  
2) 데이터 수집  
3) 학습 (`train.total_timesteps`은 처음엔 200k~400k로 짧게)  
4) 백테스트 로그 확인(최종 Equity/Return/MDD)  
5) `trade.py`로 **페이퍼 트레이딩** → 동작 확인 후 `mode: live`로 단계적 전환

---

필요하면:
- **연속 액션(SAC/TD3)**, **벡터라이즈드 병렬 환경**, **행동모사(BC) 사전학습**, **멀티심볼/멀티타임프레임** 확장도 바로 붙일 수 있게 구조 잡아놨어요.  
- 원하시면 `configs/` 추가 템플릿(예: 5m/15m/4h), **롱온리 Minervini 순정 버전**, **리스크 한도/일손실 제한** 강화도 더 써 드릴게요.
