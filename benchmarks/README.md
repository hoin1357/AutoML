# AutoML 벤치마크

정식 입력 CSV 8개와 실행 설정, 모의 고객 카드, 보고서 예시를 담았습니다. 행 수는 각 CSV의 헤더를 뺀 실제 데이터 행 수입니다. 새 실행의 보류 자료와 단계별 산출물은 실행 경로로 지정한 `var/` 아래에 생성됩니다.

## 데이터와 출처

| 입력 CSV | 행 × 열 | 작업과 정답 열 | 원천과 데이터 사용 조건 |
| --- | ---: | --- | --- |
| [Telco Customer Churn](datasets/telco_customer_churn.csv) | 7,043 × 21 | 이진 분류 · `Churn` | IBM의 통신사 이탈 예제입니다. 이 CSV 판본에 적용되는 별도 재배포 허가는 확인하지 못했습니다. [IBM 예제 소개](https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113) · [동일 구조 공개본](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| [Seattle Fremont Bridge](datasets/seattle_fremont_bike_daily_2022_2025.csv) | 1,461 × 10 | 시계열 회귀 · `total_bikes` | 시애틀시 자전거 계수기를 2022-01-01~2025-12-31 일별로 집계했습니다. 시 공개 데이터 포털 조건을 따릅니다. [Fremont Bridge Bicycle Counter](https://data.seattle.gov/Transportation/Fremont-Bridge-Bicycle-Counter/65db-xm6k) |
| [Ames Housing](datasets/ames_housing_rmsle.csv) | 2,930 × 81 | 회귀 · `log_sale_price` | Dean De Cock의 전체 Ames 주택 거래 자료입니다. 열 이름을 정리하고 `SalePrice`를 `log(1 + SalePrice)`로 바꿨습니다. 이 판본의 별도 재배포 허가는 확인하지 못했습니다. [원 논문](https://doi.org/10.1080/10691898.2011.11889627) |
| [Give Me Some Credit](datasets/gmsc_credit_150k.csv) | 150,000 × 12 | 이진 분류 · `SeriousDlqin2yrs` | Kaggle 대회의 학습 자료에 행 식별자 `BorrowerId`를 붙인 판본입니다. 대회 약관과 원본의 재배포 허가를 확인해야 합니다. [대회 데이터](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) · [대회 규칙](https://www.kaggle.com/competitions/GiveMeSomeCredit/rules) |
| [Hotel Booking Demand](datasets/hotel_bookings.csv) | 119,390 × 33 | 이진 분류 · `is_canceled` | Nuno Antonio, Ana de Almeida, Luis Nunes가 공개한 호텔 두 곳의 예약 자료입니다. 통합 판본에 `booking_id`를 추가했습니다. 원 논문은 CC BY 4.0입니다. 사용 시 원 출처를 표시합니다. [원 논문 및 데이터](https://doi.org/10.1016/j.dib.2018.11.126) · [통합 공개본](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| [Credit Card Default](datasets/credit_card_default_30k.csv) | 30,000 × 25 | 이진 분류 · `default_next_month` | I-Cheng Yeh의 UCI 자료에서 식별자와 정답 열 이름을 정리했습니다. UCI는 CC BY 4.0으로 표시합니다. [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) |
| [NYC MTA Daily](datasets/nyc_mta_daily.csv) | 5,480 × 11 | 시계열 회귀 · `ridership` | MTA 일별 교통량에서 5개 수단의 2022-01-01~2024-12-31 자료를 정리했습니다. 뉴욕주 공개 데이터 포털 조건을 따릅니다. [MTA Daily Ridership Data](https://data.ny.gov/Transportation/MTA-Daily-Ridership-Data-2020-2025/vxuj-8kew) |
| [UCI Bank Marketing](datasets/uci_bank_marketing.csv) | 5,999 × 18 | 이진 분류 · `y` | Sérgio Moro, Paulo Cortez, Paulo Rita의 UCI 은행 마케팅에서 정리한 표본입니다. UCI는 CC BY 4.0으로 표시합니다. [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) |

CSV에는 각 원천의 사용 조건이 적용됩니다. 별도 재배포 허가가 확인되지 않은 파일은 외부 게시 전에 원천 약관과 권리자의 허가 범위를 확인하세요. [CC BY 4.0 사용 조건](https://creativecommons.org/licenses/by/4.0/)

## 실행 설정과 모의 고객 카드

| CSV | `--config` | `--customer-card` |
| --- | --- | --- |
| `telco_customer_churn.csv` | [telco_churn_config.json](configs/telco_churn_config.json) | [telco_churn_customer.json](configs/telco_churn_customer.json) |
| `seattle_fremont_bike_daily_2022_2025.csv` | [seattle_bike_config.json](configs/seattle_bike_config.json) | [seattle_bike_customer.json](configs/seattle_bike_customer.json) |
| `ames_housing_rmsle.csv` | [ames_rmsle_config.json](configs/ames_rmsle_config.json) | [ames_rmsle_customer.json](configs/ames_rmsle_customer.json) |
| `gmsc_credit_150k.csv` | [gmsc_config.json](configs/gmsc_config.json) | [gmsc_customer.json](configs/gmsc_customer.json) |
| `hotel_bookings.csv` | [hotel_config.json](configs/hotel_config.json) | [hotel_businessman_customer.json](configs/hotel_businessman_customer.json) |
| `credit_card_default_30k.csv` | [credit_card_default_config.json](configs/credit_card_default_config.json) | [credit_card_default_customer.json](configs/credit_card_default_customer.json) |
| `nyc_mta_daily.csv` | [nyc_mta_config.json](configs/nyc_mta_config.json) | [nyc_mta_customer.json](configs/nyc_mta_customer.json) |
| `uci_bank_marketing.csv` | [uci_bank_config.json](configs/uci_bank_config.json) | [uci_bank_customer.json](configs/uci_bank_customer.json) |

설정은 정답, 식별자, 분할 방식과 합의된 점수를 지정합니다. 실행 시 상담과 온톨로지가 결정 시점에 사용할 수 있는 입력을 검토합니다. 시애틀의 당일 방향별 합계, 은행 통화 시간 `duration`, 호텔의 `reservation_status`와 `reservation_status_date`는 예측 뒤에 확정되므로 입력에서 제외합니다.

## 실행 예시

저장소 루트의 PowerShell에서 실행합니다. `.\scripts\setup.ps1`로 환경을 만들고 Codex CLI에 로그인한 뒤 계정에서 쓸 수 있는 모델 이름을 지정하세요. OpenAI API로 실행하려면 두 provider를 `openai`로 바꾸고 API 연결을 설정합니다. [설치 및 계정 연결](../README.md)

```powershell
$labPython = '.\.venv\Scripts\python.exe'
$serviceModel = 'gpt-6.2-sol'
$customerModel = 'gpt-6.1-terra'
& $labPython -m harness run-pipeline `
    --data benchmarks/datasets/uci_bank_marketing.csv `
    --config benchmarks/configs/uci_bank_config.json `
    --customer-card benchmarks/configs/uci_bank_customer.json `
    --output-dir var/benchmark-uci-bank `
    --provider codex-cli --model $serviceModel `
    --customer-provider codex-cli --customer-model $customerModel `
    --no-public-data
```

다른 사례는 표에서 해당하는 CSV, 설정, 모의 고객 카드를 함께 바꾸고 새 출력 폴더를 지정합니다. `--no-public-data`는 외부 자료 조회와 추가 라이브러리 설치를 끕니다. 지정한 LLM에는 상담 내용과 자료 요약 등이 전달되며, 웹 검색 도구는 제공하지 않습니다. Kaggle·GitHub 해답이나 비교 대상 코드를 입력하지 마세요. 사전학습으로 이미 알려진 지식의 영향은 분리할 수 없습니다. 원격 LLM도 금지하는 검증에는 Python 모의 응답과 `offline=True`를 사용합니다.

실험 비용은 `pipeline_summary.json`의 `llm_usage.total`과 `stages.design_run.llm_usage`를 나눠 확인합니다. 전체에는 모의 고객과 상담, 온톨로지, 분할 설계 호출도 포함됩니다. 기본 24시간·100만 토큰은 모델 설계 단계에만 적용됩니다. 일부 호출의 사용량이 빠졌다면 `tokens`는 `null`이며 `known_tokens`는 확인된 부분합입니다. [사용량과 재시도 기록](../docs/model-lab.md#통합-실행의-llm-사용량)

호텔 예약의 `duplicate_group_columns`는 결정 전 입력 29개가 모두 같은 행을 같은 쪽에 둡니다. 119,390행 중 기존 최종 평가 23,878행에서 개발 자료와 입력이 겹친 행은 7,733개였고 새 최종 평가 24,128행에서는 0개였습니다. 이는 동일한 관측 입력을 묶은 결과이며 실제 예약의 동일 여부는 알 수 없습니다. 내부 교차 검증 분할은 그대로입니다. 아래 run4 점수는 이전 분할의 기록이므로 새 조건에서는 모델과 기준 규칙 모두 다시 평가해야 합니다.

## 결과 예시

- [호텔 고객 보고서](sample_reports/hotel_booking_customer_report.md)는 기존 `run4` 결과를 옮긴 예시입니다. 실제 취소 중 찾아낸 비율(66.96%)과 취소로 예측한 예약 중 실제 취소 비율(92.33%)을 각각 100건당 약 67건과 92건으로 표시했습니다. 보증금 유형별 과거 취소율과 새 예측의 건당 점수(0.251570점, 0.164587점), 평가 건수(23,878건), 놓친 건수와 가중치(놓침 1점, 헛경보 2점)로 잘못 고른 건수를 계산했습니다. 실제 확인 전화의 효과는 별도 검증이 필요합니다.
- 신용카드 실상담 합의 예시입니다. 상담에서는 개발 표본 24,000명의 자료 요약을 보고, 과거 기준월에 연체한 고객의 이후 3개월 납부 총액을 집계하기로 했습니다. 3개월 뒤 미납 잔액 예측은 보류했습니다. 위 모의 고객 카드는 별도로 추가한 다음 달 미납 분류 예제입니다. 합의 예시 JSON에는 상담 원본 영수증과 전체 대화가 없어 `--agreement`로 실행할 수 없습니다. [신용카드 실상담 합의](sample_reports/credit_card_live_consultation_handoff.json)
