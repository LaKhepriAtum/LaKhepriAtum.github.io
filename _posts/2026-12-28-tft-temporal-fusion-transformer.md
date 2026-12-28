---
layout: post
title: "정적 정보, 미래에 알 수 있는 값, 과거에만 보이는 값을 나눠 받는 예측 모델: Temporal Fusion Transformer"
date: 2026-12-28 10:50:00 +0900
tags: [time-series, transformer, interpretability, probabilistic-forecasting, attention]
curriculum_id: "ts-tft"
arxiv_id: "1912.09363"
paper_title: "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"
paper_url: https://arxiv.org/abs/1912.09363
code_url: https://github.com/google-research/google-research/tree/master/tft
paper_authors: "Bryan Lim (University of Oxford), Sercan Ö. Arık, Nicolas Loeff, Tomas Pfister (Google Cloud AI)"
excerpt: "실무 예측에는 매장 위치 같은 고정 정보, 휴일처럼 미리 아는 미래 값, 방문자 수처럼 지나고 나서야 아는 값이 섞여 들어옵니다. TFT는 이 세 종류를 구조적으로 나눠 받고, 변수 선택 가중치와 공유 값 어텐션으로 어떤 변수와 어느 시점을 봤는지 보여 주면서 네 데이터셋에서 기존 모델보다 분위수 손실을 3~26% 낮췄습니다."
---

## 한 줄 요약

TFT는 정적 정보, 미래에도 아는 입력, 과거에만 관측되는 입력을 서로 다른 경로로 받아 여러 시점 앞의 분위수를 한 번에 내는 모델입니다. 게이트로 필요 없는 층을 건너뛰고, 시점마다 쓸 변수를 고르며, LSTM과 어텐션 한 층으로 시간 관계를 잡습니다. 네 데이터셋에서 다음으로 좋은 모델보다 손실이 3~26% 낮았고, 변수 중요도와 어텐션 패턴을 그대로 꺼내 볼 수 있습니다.

## 배경: 어떤 문제를 풀려는가

이 글은 커리큘럼 시계열 트랙의 세 번째 글입니다. [DeepAR](/2026/12/01/deepar-probabilistic-forecasting/)의 확률 예측과 [N-BEATS](/2026/12/14/nbeats-neural-basis-expansion/)의 해석 가능한 예측을 먼저 보면 좋습니다. 어텐션 계산은 [Transformer](/2026/11/23/transformer-attention-is-all-you-need/) 글과 같습니다.

N-BEATS는 과거 값 하나만 보는 단변량 모델이었습니다. 하지만 편의점의 다음 달 판매량을 예측하려면 세 종류의 정보가 섞여 들어옵니다. 매장 도시와 상품 분류 같은 **정적 정보**, 공휴일과 잡아 둔 할인 행사 같은 **미래에 아는 입력**, 방문 고객 수와 유가처럼 내일이 돼야 아는 **과거에만 보이는 입력**입니다.

저자들은 기존 모델이 이 차이를 무시했다고 지적합니다(1절, 2절). DeepAR 같은 자기회귀 모델은 외부 변수의 미래 값을 모두 안다고 가정하고, 많은 모델이 정적 정보를 매 시점 입력에 그냥 이어 붙입니다. 해석도 문제였습니다. 일반 어텐션은 어느 시점이 중요한지는 알려 줘도 그 시점의 어떤 변수가 중요했는지는 구별하지 못합니다.

## 핵심 아이디어

### 문제 정의

엔터티(매장, 상품, 센서) 하나를 기준으로 쓰면 예측 목표는 다음과 같습니다(3절, 식 1).

`ŷ(q, t, τ) = f_q(τ, y[t-k:t], z[t-k:t], x[t-k:t+τ], s)`

`q`는 분위수(0.1, 0.5, 0.9), `τ`는 1부터 `τ_max`까지의 예측 거리입니다. 목표값 `y`와 관측 전용 입력 `z`는 현재 시점 `t`까지만, 미리 아는 입력 `x`는 `t+τ`까지 들어가고, `s`는 정적 정보입니다.

### 게이트 잔차 네트워크(GRN)

모델 곳곳에 같은 부품이 들어갑니다(4.1절, 식 2~5).

`GRN(a, c) = LayerNorm(a + GLU(W1·ELU(W2·a + W3·c + b2) + b1))`

`GLU(γ) = σ(W4·γ + b4) ⊙ (W5·γ + b5)`

`a`는 주 입력, `c`는 정적 맥락 벡터(없으면 0)입니다. ELU를 낀 두 층이 비선형 변환을 하고, GLU의 시그모이드 게이트가 그 결과를 얼마나 섞을지 정합니다. 게이트가 0에 가까우면 `a`가 거의 그대로 나가 층을 건너뛴 것과 같습니다. 깊은 변환이 필요한지를 모델이 샘플마다 정하는 셈입니다.

### 변수 선택 네트워크

시점마다 변수별 가중치를 소프트맥스로 만들고, 변수마다 따로 GRN을 통과시킨 결과를 가중합합니다(4.2절, 식 6~8).

`v_t = Softmax(GRN(Ξ_t, c_s))`, `ξ̃_t = Σ_j v_t(j) · GRN_j(ξ_t(j))`

가상의 숫자로 따라가 보겠습니다. 과거 입력이 판매량, 행사 여부, 요일 세 개이고, GRN이 낸 점수가 2.0, 1.0, 0.0이라고 합시다. 소프트맥스를 거치면 가중치는 0.665, 0.245, 0.090입니다. 변수별 GRN 출력을 1차원으로 단순화해 1.2, -0.5, 0.3이라고 하면, 이 시점의 입력은 `0.665×1.2 + 0.245×(-0.5) + 0.090×0.3 ≈ 0.703`입니다. 이 가중치 0.665를 그대로 판매량의 중요도로 읽을 수 있습니다.

### 정적 맥락과 시간 처리

정적 정보로 맥락 벡터 네 개를 만들어(4.3절) 변수 선택(`c_s`), LSTM 초기 상태(`c_c`, `c_h`), 정적 보강 층(`c_e`)에 따로 꽂습니다. 시간 축은 세 단계로 처리합니다(4.5절). 과거 구간은 LSTM 인코더, 미래 구간은 LSTM 디코더에 넣고(위치 인코딩을 대신함), 그 출력을 `c_e`와 함께 GRN에 넣은 뒤, 과거와 미래를 합친 `N = k + τ_max + 1`개 위치에 마스크를 건 셀프 어텐션 한 층을 씁니다.

어텐션은 일반 멀티 헤드와 조금 다릅니다(4.4절, 식 13~16).

`Ã(Q, K) = (1/H) Σ_h Softmax(Q·W_Q(h) · (K·W_K(h))ᵀ / √d_attn)`, `출력 = Ã(Q, K) · V · W_V · W_H`

일반 멀티 헤드는 헤드마다 값 투영이 달라 헤드별 가중치를 합쳐 읽을 수 없습니다. TFT는 값 투영 `W_V`를 모든 헤드가 공유하고 어텐션 행렬을 평균합니다. 가상의 예로 헤드 1이 세 시점에 0.7, 0.2, 0.1을, 헤드 2가 0.1, 0.2, 0.7을 줬다면 평균 행렬은 0.4, 0.2, 0.4입니다. 값이 공유되므로 이 평균이 실제로 값에 곱해진 가중치입니다.

### 분위수 출력과 손실

출력은 분위수마다 선형 층 하나입니다(4.6절). 손실은 분위수 손실의 평균입니다(5절, 식 25).

`QL(y, ŷ, q) = q·max(0, y − ŷ) + (1 − q)·max(0, ŷ − y)`

실제 값이 100이라고 합시다(가상의 숫자). 90% 분위수 예측이 110이면 넘친 10에 0.1을 곱해 손실이 1.0이고, 90이면 모자란 10에 0.9를 곱해 9.0입니다. 같은 10이라도 모자라면 아홉 배를 물리므로 위쪽 분위수는 넉넉하게 잡힙니다. 평가 지표 P50, P90은 이 손실의 합을 실제 값 절댓값의 합으로 나누고 2를 곱한 q-Risk입니다(식 26).

### 의사 코드

```python
def tft_forward(static, past_obs, past_known, future_known):
    zeta = static_vsn(static)
    c_s, c_e, c_c, c_h = [grn_k(zeta) for grn_k in static_encoders]
    past = vsn_past(concat(past_obs, past_known), c_s)  # 목표값 포함
    fut = vsn_future(future_known, c_s)                # 관측 전용 변수 없음
    h_enc, state = lstm_enc(past, init=(c_h, c_c))
    h_dec = lstm_dec(fut, init=state)
    phi = gated_skip(concat(past, fut), concat(h_enc, h_dec))
    theta = grn_enrich(phi, c_e)
    beta = interp_mha(theta, theta, theta, causal_mask)
    psi = gated_skip(phi, grn_ff(gated_skip(theta, beta)))
    return [head_q(psi[-tau_max:]) for head_q in quantile_heads]
```

## 실험 결과

### 설정

| | Electricity | Traffic | Retail | Volatility |
|---|---|---|---|---|
| 엔터티 수 | 370 | 440 | 130k | 41 |
| 과거 길이 k | 168 | 168 | 90 | 252 |
| 예측 길이 τ_max | 24 | 24 | 30 | 5 |
| 상태 크기 | 160 | 320 | 240 | 160 |

표 1의 값입니다. 소매는 Favorita 식료품 판매, 변동성은 주가지수의 일별 실현 변동성입니다. 변동성 엔터티 수는 표 1에 41, 6.1절 본문에 31로 논문 안에서 엇갈립니다. 비교 대상은 ARIMA, ETS, TRMF, DeepAR, DSSM, ConvTrans, Seq2Seq, MQRNN이고, 소매와 변동성에서는 자기회귀 모델에 모르는 미래 입력을 마지막 관측값으로 채웠습니다(6.4절).

### 주요 결과

| 데이터셋 | 지표 | 다음으로 좋은 모델 | TFT |
|---|---|---|---|
| Electricity | P50 | 0.059 (ConvTrans) | 0.055 |
| Electricity | P90 | 0.034 (ConvTrans) | 0.027 |
| Traffic | P50 | 0.105 (Seq2Seq) | 0.095 |
| Traffic | P90 | 0.075 (Seq2Seq) | 0.070 |
| Retail | P50 | 0.379 (MQRNN) | 0.354 |
| Retail | P90 | 0.152 (MQRNN) | 0.147 |
| Volatility | P50 | 0.042 (Seq2Seq, MQRNN) | 0.039 |
| Volatility | P90 | 0.021 (Seq2Seq, MQRNN) | 0.020 |

표 2의 수치입니다. 저자들은 다음으로 좋은 모델보다 3~26%, 평균으로 P50 7%, P90 9% 낮다고 정리합니다(표 2 설명, 6.5절).

### 무엇이 중요한가

부품을 하나씩 바꾼 실험입니다(6.6절, 그림 3).

| 바꾼 것 | 대체 방식 | 결과 |
|---|---|---|
| 게이트 | GLU를 선형 층과 ELU로 | P90 평균 1.9% 악화, 변동성에서 4.1% |
| 정적 인코더 | 맥락 벡터를 0으로, 정적 정보는 모든 입력에 연결 | P90 평균 2.6% 넘게 악화 |
| 변수 선택 | 샘플별 가중치 대신 학습되는 고정 계수 | P90 평균 4.1% 악화 |
| 셀프 어텐션 | 학습되는 N×N 고정 행렬 | 시간 부품 합쳐 P90 평균 6% 넘게, 일부 데이터 20% 넘게 악화 |
| LSTM 국소 처리 | 일반 위치 인코딩 | 위와 같음 |

데이터셋별 최대 악화 폭은 P50 3.6~23.4%, P90 4.1~28.4%입니다(그림 3 설명). 예외로 전력 데이터에서는 국소 처리 층을 빼도 P50 손실이 줄었는데, 저자들은 하루 주기가 지배적인 데이터라서 그렇다고 해석합니다.

### 해석 결과

소매 데이터의 변수 선택 가중치 중앙값을 보면(표 3) 정적 정보에서는 상품 번호(0.230)와 매장 번호(0.161), 과거 입력에서는 판매량 로그(0.324), 미래 입력에서는 국경일(0.220)과 행사 여부(0.170)가 높았습니다. 어텐션은 전력과 교통에서 하루 간격으로 솟았습니다(7.2절).

## 한계

논문 결론은 한계를 따로 적지 않았습니다. 읽으면서 보인 점은 다음과 같습니다.

- **입력 길이가 짧습니다.** 어텐션 비용은 N의 제곱입니다. 전력 설정의 N은 193(쌍 약 3만 7천 개)이지만, 몇 달치 시간 단위 데이터를 넣으면 금방 커집니다.
- **가중치는 인과가 아닙니다.** 변수 선택 가중치는 모델이 무엇에 기댔는지를 보여 줄 뿐, 그 변수가 판매를 움직였다는 증거는 아닙니다. 상관된 변수끼리는 가중치가 나뉘어 둘 다 작아 보일 수도 있습니다(글쓴이 해석).
- **분위수가 엇갈릴 수 있습니다.** 분위수마다 선형 출력이 따로 있고 순서를 강제하는 장치가 없어, 90% 예측이 50% 예측보다 낮아지는 경우를 막지 못합니다(글쓴이 해석).

긴 입력 문제는 커리큘럼의 다음 글인 Informer와 Autoformer가 정면으로 다룹니다. 그 뒤의 DLinear는 그렇게 복잡한 Transformer가 정말 필요한지 되묻고, TimesFM과 Chronos는 데이터셋마다 따로 학습하는 대신 사전학습한 모델 하나로 예측하는 방향으로 갑니다.

## 실무에서 가져갈 점

- **표준 구현이 많습니다.** PyTorch Forecasting(sktime), Nixtla NeuralForecast, NVIDIA Deep Learning Examples가 TFT를 제공하고, Google Cloud Vertex AI 예측도 TiDE, Seq2Seq+와 함께 TFT를 학습 방식으로 둡니다. 논문은 2021년 International Journal of Forecasting에 실렸습니다.
- **입력 분류가 성능의 절반입니다.** 가장 흔한 실수는 실제 날씨처럼 미래에는 모르는 값을 미래 입력에 넣는 것입니다. 서비스에서는 그 값이 없어 성능이 무너집니다. 예보값을 쓸 거라면 학습 때도 당시의 예보를 넣어야 합니다.
- **분위수를 정렬하세요.** 출력 뒤에 정렬해 두면 재고 계산 같은 후속 로직이 엉키지 않습니다.

## 원문

- 논문: [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363)
- 코드: <https://github.com/google-research/google-research/tree/master/tft>
