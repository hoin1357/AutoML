# AutoML · 비전문가를 위한 AI 데이터 사이언티스트

**고객이 오늘 업무 고민과 표 데이터를 맡기면, 첫 상담에서 목표를 함께 정하고 다음 날 그 결과를 업무에 쓸 수 있게 한다.** 업종은 넓게 두고 표 데이터로 예측할 수 있는 문제부터 맡는다. 고객은 모델이나 평가지표를 고를 필요가 없다. 어떤 결정을 어떻게 바꾸면 좋을지 설명하는 보고서와, 검증을 통과한 경우 새 자료에 반복 적용할 수 있는 모델 또는 규칙을 제공한다.

이 문서는 **2026-12-13 기준 v3.5 작업본**을 설명한다. `v3.5`는 실행 흐름의 이름이다. Python 패키지 `shopping-research-harness`와 활성 프롬프트 릴리스는 각각 `3.0.0`이다. [설치와 사용](../README.md) · [코드 구조](architecture.md) · [활성 매니페스트](../prompts/manifest.json)

## 1. 만들고 있는 서비스

### 한 건의 의뢰가 끝나는 과정

예를 들어 호텔 담당자가 “취소가 많아서 빈방이 생겨요”라고 말한다. 상담 AI는 지금 취소를 어떻게 확인하는지, 언제 몇 건까지 연락할 수 있는지 묻는다. 통화 효과를 입증할 자료가 없다면 “내일 도착할 예약 중 취소 위험이 큰 순서로 하루 20건까지 확인해 볼까요?”처럼 원래 목적에 맞는 대안을 제시한다. 20건은 예시다. 고객이 10건으로 바꾸면 수정한 제안을 보여 주고 명확히 수락한 뒤에만 연구를 시작한다.

1. **처음에 함께 결정한다.** 고객은 원안을 유지하거나 목적 안에서 제안을 수정·수락·거절한다. 허용한 자료와 제외한 입력, 현재 방법, 실수의 손해, 적용 시점과 성과 조건을 기록한다.
2. **맡긴 뒤에는 AI가 연구한다.** 온톨로지 AI가 자료의 뜻과 관측 한계를 살펴 현장 가설을 세우고, Search에서 근거와 반례를 찾는다. 모델 연구자는 다음 실험과 종료를 결정한다. 세 관점 비교를 선택하면 같은 Search 근거에 현장·통계·머신러닝 관점을 교대로 적용한다. 분할 설계는 연구 전 평가 조건을 고정하는 별도 호출이다. 연구 중에는 고객을 다시 부르지 않는다.
3. **다음 업무에서 쓴다.** 고객은 보고서 첫 부분에서 어떤 예약에 무엇을 할지, 현행 방법보다 왜 나은지, 언제 쓰면 안 되는지 읽는다. 승인이 나면 같은 환경에서 새 예약 CSV로 예측과 우선순위를 받는다. 취소 위험이 높다는 결과만으로 전화가 취소를 막는다고 결론짓지 않는다.
4. **적용 보류도 설명한다.** 자료 부족, 규칙으로 충분한 경우, 평가 기준 미확정, 독립 평가 미달, 실행 장애를 구분한다. 판단에 필요한 다음 자료와 시점 또는 운영 조치를 남긴다. 상담에서 규칙을 권한 것과 실제 검증한 규칙을 구분한다.

### 개발 순서와 완료 기준

| 우선순위 | 고객에게 필요한 변화 | 확인할 근거 |
| --- | --- | --- |
| 현재 · 상담과 합의 | 일상어로 의뢰하고 제안을 고친 후 연구를 맡긴다. | 최종 수락 발언이 평가 조건과 연결되고 이후 재질문이 없다. |
| 현재 · 자율 연구 | 선택한 연구 방식으로 예산 안에서 실험한다. | 제안과 실제 집계를 분리하고 승인된 입력과 동일한 비용·구간에서 규칙과 비교한다. |
| 현재 · 전달과 재사용 | 한국어 보고서를 읽고 새 CSV로 같은 결정을 반복한다. | 승인된 실행에만 양식이 생기고 재학습과 LLM 호출 없이 예측한다. |
| 다음 검증 | 사람이 실제로 맡긴 문제에서 상담 품질, 연구의 깊이와 비용을 확인한다. | 상담 수정 횟수, 고객이 이해한 다음 행동, 기준 대비 손해, 최악 구간, 소요 시간과 토큰, 새 파일 예측 성공을 함께 기록한다. |
| 장기 | 실제 결과를 받아 성능 변화를 관리하고, 고객이 원하면 새로운 업무 기회까지 찾는 AI 컨설턴트로 넓힌다. | 고객별 시스템 연동, 자동 재학습, 독자적인 사업 목표 발굴은 별도 단계로 둔다. |

### 첫 상담에서 합의할 범위

- 상담에서 평소 말로 최근 어려웠던 일을 듣고, 누가 언제 어떤 단위로 판단해 무슨 행동을 할지 확정한다. 현재 쓰는 규칙, 처리할 수 있는 건수, 놓침과 헛경보의 손해, 특히 중요한 구간도 합의한다. 다음 결정을 가로막는 질문을 한 번에 1~2개씩 묻는다.
- `predictive_modeling`은 원래 목표를 예측한다. `reframed_prediction`은 고객이 다시 수락한 좁은 결과나 단위에서 판단을 돕는다. 제공 자료로 충분한 현장 규칙은 `rule_first`로 보낸다. 필요한 결과나 결정 전 입력이 없으면 `blocked_needs_data`로 보류하고, 필요한 원천·키·시각을 짚는다.
- 고객이 확인한 조건, 거절한 조건, 남은 가설은 실제 수락 발언과 연결한다. 예측 점수와 조치의 효과는 별개다. 조치 효과에는 적절한 비교 자료가 필요하다. [상담 지침](../prompts/consultation.md) · [고객 합의 계약](../src/harness/contracts/consultation.py)

### 데이터의 뜻과 시점을 보존한다

- 1차 LinkML 온톨로지는 원장, 결정 단위, 실제 키·관계, 열의 의미와 공개 시각을 기록한다. 정적 스냅샷은 정답·ID·사후값·제외 열을 빼고 실제 속성을 승인 범위 안에서 폭넓게 등록한다. 행별 조회 시각을 모르면 정적 오프라인 평가 조건과 운영 전 확인 사항으로 남긴다.
- 시간순 자료는 결정·결과 발생·확정·공개 시각과 정정 판본을 구분한다. 개발 자료의 과거 이력은 별도 허용 경계에 보존한다. 과거 행의 결과나 지연된 값은 해당 예측 시점까지 확인·공개된 경우에 이력으로 쓴다. 원본 식별 코드의 앞자리 `0`, 진짜 0, 누락·품절·미노출도 구별한다.
- 통합 실행은 상담에서 허용한 공개 자료와 외부 표의 원천·키·발행 시각을 검증하고 당시 알 수 있던 판본을 연결한다. 당시 판본이나 수신 시각을 확인할 수 없으면 운영 요청에 자료와 확인 방법을 남긴다. 벤치마크에는 외부 검색과 공개 자료 수집을 쓰지 않는다. 논문·Kaggle·GitHub 자동 검색은 현재 제공하지 않는다. [온톨로지 역할](../prompts/ontology.md) · [외부 자료 사용 조건](service-ontology-research.md)

### 공정한 검증 안에서 모델 설계는 자유롭게 한다

- 독립 분할 설계가 시간순·그룹·층화 중 자료에 맞는 방법과 지표 방향, 오류 비용, 비교 규칙, 중요 구간을 고정한다. Search EDA와 모델 설계는 격리된 Search 데이터와 개발 피드백을 쓴다. Hidden Confirmation은 최종 Search 후보 한 개에 한 번 적용한다. Final Holdout은 별도 봉인하고, 후보 선택과 피드백에 섞이지 않게 한다. [분할 역할](../prompts/split_design.md) · [Search EDA 역할](../prompts/ontology_search_eda.md)
- 모델 연구자는 `experiment` 단축 명세 또는 `fit`·`predict`를 가진 Python 후보를 직접 작성한다. 승인된 입력 안에서 특성과 전처리를 결정하고 가능하면 전체 승인 특성을 쓴 기준 모델과 비교한다. `mlkit`은 선택이며 설치가 허용된 환경에서는 `request_library`로 라이브러리를 요청할 수 있다. EDA의 주의 사항은 운영 전 확인 조건으로 남긴다.
- 8개 워커 스레드를 기본으로 빠른 검사와 전체 Search를 반복한다. 단순 규칙을 이기는 것이 최소 조건이다. Beat-Your-Best 방식으로 자기 최고 점수, 최악 폴드, 중요 구간을 개선하고 탐색의 추가 이득이 작아지면 승격을 요청한다. 심판은 안전성·재현성·등록 기준을 다시 확인한다. 실패 때는 확인 가능한 단계·폴드·원인과 모델 실행 실패인지 LLM 연결 실패인지 구분한 상태를 넘긴다.
- 스태킹·블렌딩은 내부 폴드에서 각 행을 그 행을 학습하지 않은 모델로 예측한 OOF 값을 쓴다. 타깃 인코딩 역시 내부 학습 폴드의 통계로 검증 행을 변환한다. 내부 폴드에도 시간·그룹·공개 시각 제약이 적용된다. 심판이 검증한 Search OOF 캐시는 같은 경계에서 재사용할 수 있다. [자율 설계 역할](../prompts/autonomous_model_design.md) · [OOF 캐시](../src/harness/model_lab/oof_cache.py) · [타깃 인코딩 테스트](../tests/local/test_components_v3_target_encoding.py)

### 결과물과 성공 기준

- 모델 연구에는 기본 24시간과 입력·출력 합계 100만 토큰을 배정한다. 모델 연구자가 남은 가설의 가치와 시간을 보고 스스로 끝낸다. 상담·온톨로지·분할·최종 평가는 별도라서 다음 날 전달은 목표다. 프로그램은 반복 계산, 동일 코드 재사용, 비교 요약과 선택적 상세 조회를 맡는다. [예산과 실험 방법](model-lab.md)
- 통합 실행은 `full_development_before_holdout`를 기본으로 한다. Confirmation 통과 뒤 확정한 후보와 정책을 보류 구간 이전의 전체 개발 자료로 다시 맞춘다. 최종 자료의 해시를 대조하고 심판이 잠금·청구·원자적 기록으로 공식 평가를 한 번만 확정한다. [통합 실행](../src/harness/pipeline.py) · [고정 심판](../src/harness/model_lab/referee.py)
- 고객 보고서는 1장에 검증 수치와 비교 결과, 2장에 현장 확인 방법과 사용 조건을 담는다. 프로그램이 수치와 판정을 고정하고 최종 승인 후 여유가 있을 때만 기존 AI에 요약과 집계를 보내 해석 한 문장과 활용 예시 세 문장을 요청한다. 실패하거나 예산이 부족하면 기본 안내를 쓴다. 보류된 경우에는 사유와 다음 단계를 설명한다. 개발 기록과 운영팀의 자료 요청은 `customer_report.json`에 남긴다. [보고서 지침](../prompts/customer_report.md) · [보고서 렌더러](../src/harness/reporting/customer_report.py)
- 고객의 현재 방식 대비 개선과 실제 사용 가능성을 우선한다. 전문가 모델과의 비교는 같은 입력 권한·분할·지표·비용에서 연구 역량을 점검하는 보조 수단이다. 공개 대회 성적은 해당 대회의 평가 조건에서만 해석한다.

## 2. 현재 작업본의 실행 흐름

```mermaid
flowchart TD
    A[원천 접수와 보류 자료 봉인] --> B[개발 자료 요약과 고객 상담]
    B -->|제안 수정| B
    B -->|예측 범위 수락| C[1차 온톨로지와 허용 자료 연결]
    B -->|규칙 우선 또는 자료 부족| J
    C -->|필수 조건 미충족| J
    C --> D[설계 패키지와 독립 분할 고정]
    D --> E[2차 온톨로지와 Search EDA]
    E --> F[후보 설계와 Search 평가]
    F -->|개발 피드백| F
    F --> G[선정 후보 한 개의 Hidden Confirmation]
    G -->|통과| H[개발 자료 전체로 최종 학습]
    A -->|평가자 보관| I[봉인 Holdout 공식 평가]
    H --> I
    I --> J[고객 보고서]
    J -->|공식 승인| K[새 CSV에 같은 모델 또는 규칙 적용]
    F -->|규칙 권고| I
    F -->|자료 보강 또는 미달| J
    G -->|검증 미달| J
```

| 단계 | 실제 작업 | 주요 기록 |
| --- | --- | --- |
| `reserve_data` | 보류 구간을 선분리하고 해시·행 수·시점 경계를 등록한다. 시간순 자료는 결과 확정 지연도 반영한다. | `05_splits/data_partition.json` |
| `profile` | 개발 원천만 구조·열·결측 요약을 만든다. | `01_profile/source_profile.json` |
| `consultation` | 실제 고객과 대화한다. 검증용 모의 고객 또는 기존 수락 영수증·대화도 지원한다. | `02_consultation/` |
| `ontology` | 내부 열의 가용성을 검증하고 외부 연결 또는 자료 요청을 남긴다. | `03_ontology/` |
| `build_package` | 합의와 온톨로지를 승인 입력·이력 전용 입력·정답 바인딩으로 컴파일한다. | `04_package/design_package.json` |
| `design_splits` | 등록한 봉인 경계를 보존하며 Search·Confirmation, 심판 지표·규칙·중요 구간을 확정한다. | `05_splits/execution_contract.json`, `split_plan.json`, `recipe.json` |
| `search_eda` | Search 전용 Python·DuckDB로 근거에 연결된 관찰을 쌓는다. | `06_search_eda/`, 격리된 `search_workspace/` |
| `design_run` | 빠른 평가와 전체 Search, 한 후보의 Confirmation을 실행한다. | `07_design_run/design_result.json`, `design_journal.jsonl`, `orchestration_state.json`, 통과 시 `ready_for_holdout.json` |
| `holdout` | 확정 모델 또는 승인된 규칙을 독립 평가하고 적용 권고를 확정한다. | `07_design_run/confirmation/` 또는 `rule_evaluation/`의 평가 영수증 |
| `customer_report` | Markdown·HTML·JSON을 저장하고 `--pdf` 요청 시 PDF를 추가한다. | `08_report/customer_report.md`, `customer_report.html`, `customer_report.json` |
| `predict` | 공식 승인과 동결된 파일을 확인하고 새 입력에 적용한다. | `08_report/input_template.csv`, 고객이 지정한 결과 CSV |

`pipeline_summary.json`은 각 단계의 진행·실패·결과와 경로를 기록한다. 실제 요약에서 `profile`·`consultation`·`ontology`는 `intake`에 묶인다. `rule_first`·`blocked_needs_data`는 상담 결정이다. `deploy_rule`·`needs_enrichment`는 모델 설계 단계의 결과다. 통합 모델 실행에는 `predictive_modeling` 또는 `reframed_prediction` 합의가 필요하다. [흐름 코드](../src/harness/pipeline.py) · [상담과 온톨로지 연결](../src/harness/_pipeline_intake.py) · [설계 패키지 검증](../src/harness/model_lab/design_package.py)

### v3.5에서 달라진 점

기본 B(`guided`)와 선택 C(`team`)가 같은 심판과 예산을 쓴다. 프로그램이 전체 Search를 통과한 단일 후보를 기준으로 결합과 보정의 효과를 같은 폴드에서 확인한다. 비교 결과와 생략 사유는 `07_design_run/design_result.json`의 `research`에 남긴다. [모드와 실행 계약](model-lab.md#연구-방식과-후보-비교) · [도메인 조사](service-ontology-research.md#도메인-가설과-문헌-조회)

아래 수치는 이전 버전의 기록이다. 다음 실험에서는 학습 범위, 주 평가 집단, 후보·시간·토큰 한도를 맞추고 B와 C의 Search 결과와 비용을 먼저 비교한다. 최종 평가 자료는 연구에 사용하지 않는다. 이전 승인 모델은 해당 실행 당시의 소스와 환경을 보존해 사용한다.

### v3.4에서 달라진 점

상담, 온톨로지, 모델 설계의 세 역할과 모델 연구자 한 명을 유지한다. 현재 실험은 Codex CLI로 실행한다. OpenAI API 연결도 지원하며 API 기반 서비스 배포는 이후 과제다.

- **상담** · 프로그램이 요청한 변경분을 직전 제안에 합쳐 전체 조건을 다시 검증한다. 수정안을 보여 주고 새 수락을 받는다. 마지막 제안 ID와 명시적 수락이 일치하면 프로그램이 같은 조건으로 인계한다. 추가 상담 호출 없이 `02_consultation/consultation_receipt.json`에 `source=accepted_offer`를 남긴다. [상담과 인계](service-ontology-research.md)
- **Search 연구** · Search에서 계산한 표본 수와 수치 근거를 `emit`으로 전달한다. 연구자는 `lab`으로 잔차와 후보별 오차 차이를 확인하고, `experiments`로 같은 평가 단계의 여러 가설을 함께 제출한다. `parent_bundle_id`로 기존 후보를 재사용하거나 설정을 바꾼다. [분석과 실험 예시](model-lab.md#search에서-오차-분석하기)
- **다음 실험 결정** · 평가 조건과 관찰 근거, 선두와 최근 후보, `research_note`를 다음 요청에 담는다. `budget_signal`은 다음 요청에 필요한 시간과 토큰이 부족할 수 있음을 알린다. 종료 여부는 연구자가 판단한다. [반복 컨트롤러](architecture.md#반복-컨트롤러)
- **사용량** · `pipeline_summary.json`의 `llm_usage`와 `llm_attempts.jsonl`에서 전체 호출과 재시도를 확인한다. 모델 설계 한도는 기본 24시간·100만 토큰으로 유지한다. [사용량 해석](model-lab.md#통합-실행의-llm-사용량)

### v3.2에서 v3.3까지

v3.2는 열린 온톨로지 관찰, 독립 분할 설계, Search 격리 공간·행별 개발 예측, 다중 폴드 검사와 후보 선정 방식을 세 단계로 도입했다. v3.3 작업은 Waves 1~5, Patches J~L, Upgrade M으로 이어졌다. 아래 표는 당시 구현을 기능별로 묶었다. 개별 작업의 변경 목록과 당시 전체 실행 로그가 확인되는 범위에서 역사 기록을 구분한다. [분할 설계](../src/harness/model_lab/split_designer.py) · [Search 탐색](../src/harness/service_ontology/search_eda.py)

| 구현 결과 | 확인한 동작 |
| --- | --- |
| 상담·온톨로지·전체 실행 | 정적 스냅샷 적용 범위, 고객 동의와 자료 출처, 공개 시각, 외부 연결, 독립 분할과 EDA를 하나의 실행으로 묶었다. [통합 실행 테스트](../tests/local/test_step5_run_pipeline.py) |
| 재현 가능한 8코어 | 빠른 검사와 공식 워커의 기본 스레드 수는 `min(8, 사용 가능한 CPU 수)`다. `HARNESS_WORKER_THREADS`로 조정한다. 직렬화 모델의 재예측 허용 오차는 `1e-5`다. [워커 설정](../src/harness/model_lab/runtime/common.py) · [재현성 비교](../src/harness/model_lab/kitchen.py) |
| OOF 및 최종 다시 맞추기 | 학습 폴드 안에서 보정·스태킹·인코딩을 검증한다. 최종 학습 작업 제한 시간은 `recipe.timeout × max(2.5, 최종 학습 행 수 / 가장 큰 Search 학습 폴드 행 수)`로 넓힌다. 이 제한은 최종 학습과 그 보정에 적용된다. [심판](../src/harness/model_lab/referee.py) · [OOF 테스트](../tests/local/test_mlkit_oof_workflow.py) |
| 원자적 보류 평가 | 계약·모델·보류 해시를 비교하고, 잠금으로 평가 신청을 한 번 등록한다. 결과는 임시 폴더에서 완성해 게시한다. 이미 확정된 공식 보류 점수에 같은 CLI를 다시 실행하면 거절된다. [영수증과 상태 테스트](../tests/local/test_referee_boundary_state.py) |
| 전송 실패와 피드백 | `timeout`, `rate_limited`, `unavailable`를 전송 상태로 기록한다. `timeout`은 지연 없이 재시도하고, 나머지 일시 오류는 15·30·60초 대기를 적용한다. 연결 문제는 모델 점수 미달과 별도로 남긴다. [전송 상태](../src/harness/broker/transport.py) · [설계 컨트롤러](../src/harness/model_lab/orchestration/controller.py) |
| 40턴 이상 탐색의 문맥 크기 | 원본 일지는 보존한다. 요청에는 최신 피드백·작업공간 결과 8개씩과 최근 공식 점수 5개를 싣는다. 후보 상세는 최근 2개·선두·직접 조회 후보 위주로 싣고 나머지는 요약한다. 작업을 이어갈 때 고정 입력과 이전 상태를 대조한다. [문맥 투영](../src/harness/model_lab/orchestration/context.py) |
| 오탐과 특성 누락 수정 | AST에서 `requests`, `query` 같은 일반 지역 이름의 오탐을 완화하고 금지된 import와 속성 접근을 계속 차단한다. 승인 입력을 첫 기준 후보에 모두 쓰도록 해 모델이 가용성을 다시 추측해서 빼는 문제를 줄인다. Search에서는 단계와 폴드를 포함한 제한된 오류를 제공한다. [후보 코드 검사](../src/harness/model_lab/kitchen.py) · [모델 프롬프트](../prompts/autonomous_model_design.md) |
| 고객 보고서 | 별도로 남겨 둔 자료의 평가 결과만 성능 비교에 쓴다. 최종 평가를 통과한 실행에 입력 양식이 있을 때 HTML에서 양식을 받을 수 있다. [출력 테스트](../tests/local/test_customer_report_export.py) |

### 이전 작업본의 검증 기록

아래 수치와 3절 사례는 상담·재사용 경로와 검증 기준을 수정하기 전의 기록이다. 새 기준의 검증에는 [직접 상담과 통합 실행](../tests/local/test_step5_run_pipeline.py), [새 파일 예측](../tests/local/test_service_prediction.py), [고객 보고서](../tests/local/test_customer_report_export.py)를 포함한다.

| 항목 | 확인 상태 |
| --- | --- |
| 당시 프롬프트 검증 | `python -m harness prompts validate` 종료 코드 0. 릴리스 해시 `c73b1cbab3a0493e13f43166fed4284561a5bb017d4e36065c4253ea861f8d57`. |
| 당시 보고서 테스트 | `tests/local/test_customer_report_export.py` 24개 통과. |
| 당시 Windows 스모크 | `scripts/smoke.ps1` 종료 코드 0. 543개 통과, 1개 건너뜀. |
| 당시 전체 테스트 수 | `pytest --collect-only -q`에서 2,395개 수집. |
| 역사 수치 | 인계 기록의 `pytest 2324+`, `Upgrade M 1221`, `smoke 516`은 해당 숫자의 원본 실행 로그를 확인하지 못했다. 현재 작업본의 검증 수치로 쓰지 않는다. 로컬의 이전 `var/stage6-smoke.log`는 132개 통과, `var/benchmarks/static-blend-100k-round2/pytest-full.log`는 993개 통과를 기록한다. |

## 3. 검증 사례

아래 보류 성적은 저장된 공개용 보고서나 승인된 집계 기록을 기준으로 적었다. Search 수치는 개발 구간의 후보 탐색 결과다. `var/experiments/` 경로는 원래 작업 환경의 로컬 실행 기록이다. 새로 복제한 저장소에는 `var/` 기록이 자동으로 생기지 않는다.

### 초기 검증 · D35, NYC MTA, UCI Bank Marketing

| 사례 | 평가 범위와 모형 성적 | 기준과 결론 |
| --- | --- | --- |
| D35 Chicago CTA | 2025년 9~12월 122일 봉인. 새 Challenger의 철도 승차량 MAE **25,591.12건/일**, 기존 Champion **34,362.82건/일**. | 최강 규칙 **41,465.92건/일**보다 38.3% 낮아 새 Champion으로 승격. 과거 합계를 언제 볼 수 있었는지는 D+3 정산 가정에 근거했다. `var/service-ontology/D35/REPORT.md` |
| NYC MTA Case A `run9` | 개발 5,005행, 봉인 455행. 과소:과대 `2:1`의 공식 가중 비용 **191,301.90 비용점/건**, RMSE **261,970.21**. | `group_median` 비용 **392,848.80 비용점/건**. `deploy_ml`. `var/experiments/step6_caseA_nyc_mta/run9/08_report/customer_report.json` |
| UCI Bank Marketing Case B `run10` | 개발 4,799행, 봉인 1,200행. 발신 전 예측에서 통화가 끝난 뒤 알 수 있는 `duration` 제외. 공식 PR-AUC **0.237807**, Brier **0.092585**. | `poutcome` 범주별 과거 비율 규칙 PR-AUC **0.199651**, Brier **0.093946**. `deploy_ml`. `var/experiments/step6_caseB_uci_bank/run10/08_report/customer_report.json` |

작업 폴더 이름에 서울대공원이 들어가지만, `D35` 실행 기록의 대상은 시카고 CTA 철도다. 서울대공원 승객이나 방문객 성적으로 인용할 근거는 확인되지 않았다. D35의 Wave 1~3은 연도별 데이터 공개 회차이며 v3.3 개발 작업 Waves 1~5와 별개다. D35의 v3.2 후속 재현 `run-v2`는 Search MAE **21,744.15**, 상태는 `ready_for_holdout`이었다. [D35 서비스 정의](../scripts/d35_data.py) · `var/experiments/d35-wave3-v32-replay/run-v2/orchestration_state.json`

### Telco Churn · Case D `run5`

개발 5,634행, 봉인 1,409행의 정적 층화 비교다. `churn_local_billing_service_blend`를 승격했고 공식 판단은 `deploy_ml`이었다. `Contract`별 과거 이탈률을 최강 단순 규칙으로 비교했다.

| 평가 | PR-AUC ↑ | ROC-AUC ↑ | Brier ↓ |
| --- | ---: | ---: | ---: |
| Search | 0.682489 | 0.851165 | 0.131942 |
| Hidden Confirmation | 0.628938 | 0.838818 | 0.137286 |
| 공식 Holdout | **0.679472** | **0.856190** | **0.132525** |

공식 규칙 PR-AUC는 **0.424298**, Brier는 **0.165756**이다. 평균 비용은 모델 **0.192335**, 규칙 **0.274663**으로 29.97% 줄었다. 전달 기록은 표준 3개 시드 LightGBM·CatBoost·블렌드를 모두 앞섰다고 적는다. 해당 재실행의 원본 점수표와 시드별 결과는 미확인이다. 실행 근거는 `var/experiments/step7_caseD_telco_churn/run5/`의 `pipeline_summary.json`, `07_design_run/confirmation/report.json`, 공식 점수 집계와 `08_report/customer_report.json`이다.

### Seattle Fremont Bike · Case C `run4`

시애틀 현지 대상일 이틀 전 17시에 하루 통행량을 예측한다. 과소:과대 비용은 `3:1`이었다. Search 최선 가중 비용 **848.082672**는 규칙 **1,207.369427**보다 **29.76%** 낮았다. ASOF 공휴일 연결은 개발 1,094행 중 **1,094행 연결, 미연결 0, 미래 누수 0**이었다. Search 폴드 2의 혼잡 평일 28일에 선두 모델은 28일 모두 과소 예측해 18,648.81대가 부족했다. 표에 기록된 7일 전 값은 18일에 11,194대가 부족했다. 당시 조회 가능한 총량·정정 이력이 없어 이 비교를 운영 시점으로 재현할 수 없었다. 과거 예보 조회도 타임아웃됐다. `needs_enrichment`로 끝나 공식 Holdout은 건너뛰었다. `var/experiments/step7_caseC_seattle_bike/run4/`의 `pipeline_summary.json`, `asof_receipt.json`, `07_design_run/design_result.json`, `08_report/customer_report.json`에 근거가 있다.

### Ames Housing · `rmsle_rematch_H`

개발 2,344행, 봉인 586행이다. 목표 `log_sale_price`가 `log(1 + SalePrice)`라 해당 스케일의 RMSE를 최소화했다. 설정 설명에는 79개 특성이 적혀 있지만 실제 레시피는 **70개**를 허용했다. `spline_ridge_partial_pooling`의 Search **0.116207**, 공식 Holdout **0.123023**으로 `deploy_ml`이었다. 공식 전체 평균 규칙은 **0.419435**다.

| 사람 비교의 전달 기록 | 로그 가격 RMSE ↓ | 근거 상태 |
| --- | ---: | --- |
| 70개 특성 LightGBM | 0.1274 | 원본 점수와 분할 미확인 |
| 70개 특성 CatBoost | 0.1241 | 원본 점수와 분할 미확인 |
| 70개 특성 SVR·스택 | 0.1174~0.1181 | 원본 점수와 분할 미확인 |
| 79개 특성 사람 기준 | 0.1115 | Top 0.3%라는 전달 기록. 대회 결과와 동일 봉인 자료 재평가 원본 미확인 |

Search **0.116207**과 사람의 공식 시험 점수를 바로 비교하면 분할 차이가 남는다. 입력을 70개와 79개로 고정한 비교를 각각 해야 특성 손실과 모델 차이를 가를 수 있다. Upgrade I는 온톨로지 특성 등록과 긴 학습의 시간 제한 보완으로 전달됐다. 당시 변경 단위·실행 원본은 미확인이다. 실제 특성 수와 하네스 점수는 `var/experiments/step8_human_benchmark_ames/rmsle_rematch_H/05_splits/recipe.json`과 `08_report/customer_report.json`에 있다.

### Give Me Some Credit · `run_direct`

정적 차주 자료 150,000행 중 개발 120,000행과 봉인 30,000행을 등록했다. `BorrowerId`를 빼고 10개 속성을 사용했다. 30~59일·60~89일·90일 이상 연체 횟수 세 열에 `96` 또는 `98`이 동시에 반복됐고 젊은 차주·소득 결측에 몰렸다. 후보는 이를 별도 표시하고 합산 횟수에서 제외했다. `DebtRatio`는 소득 양수·0·결측별로 나눴고, `RevolvingUtilizationOfUnsecuredLines`는 1 초과~10 이하와 10 초과를 나눠 표시했다. 원천 정의에서 이 값들의 뜻을 확인할 필요가 있다. `var/experiments/step9_human_benchmark_gmsc/run_direct/08_report/customer_report.json` · `07_design_run/confirmation/candidate_pipeline.py`

| 평가 | ROC-AUC ↑ | 판단 |
| --- | ---: | --- |
| ML Search OOF | **0.866727** | 적격 후보의 전체 Search 점수 |
| ML Confirmation | **0.862488** | 해당 구간의 누수·재현성 검사 통과 |
| 공식 Holdout | **0.500000** | ML 최종화 실패 후 `class_prior` 규칙 채점. `deploy_rule` |
| 전달 기록의 ML Holdout | 0.86544 | 별도 평가의 원본 미확인 |
| 전달 기록의 사람 우승 앙상블 | 0.86691 | 모델 계열 6개 조합. ML과 차이 0.00147. 동일 분할의 원본 미확인 |

최종 학습 뒤 임계값 보정의 첫 내부 폴드에서 **120.552초**에 `CANDIDATE_FINALIZATION_FAILED`가 발생했다. 공식 후보 자격은 `DISQUALIFIED_REPRODUCIBILITY`로 처리됐다. 전달 기록의 단일 코어 120,000행 재학습 **124.6초**와 Wave 2b의 8코어·시간 제한 확장은 해당 구현 작업의 설명이다. 그때의 별도 원본은 미확인이다. 로컬에서 **0.866918**이 나오는 항목은 Search의 첫 폴드다. 실행 근거는 `var/experiments/step9_human_benchmark_gmsc/run_direct/07_design_run/confirmation/report.json`과 `benchmark_summary.json`이다.

### Hotel Booking · `run4`

도심 호텔과 리조트를 15년간 총괄한 객실 영업 본부장 모의 고객과 체크인 전 취소 확인 전화를 의논했다. 헛경보:놓침 비용은 **2:1**이다. 장부 119,390행을 개발 95,512행·봉인 23,878행으로 분리했다. `booking_id`는 식별에만 쓰고 `reservation_status`·`reservation_status_date`는 사후 열로 제외했다. 계약은 **24개** 입력을 허용했다. 최종 LightGBM의 특성 생성은 `meal`, `previous_cancellations`, `required_car_parking_spaces`를 빼고 **21개** 원천 열을 사용했다. 보고서의 중요도 8개는 출력 상한이다. 49턴에서 전체 Search 후보 7개가 적격이었고, 비용이 **0.179678, 0.176733, 0.176327, 0.174783, 0.173042, 0.169378, 0.169025**로 연속 개선됐다. 워커 8코어 실행은 전달 기록에 있으며, 최종 후보 코드의 LightGBM 학습·예측은 스레드 4개를 지정했다.

| 평가 | 비용점/건 ↓ | ROC-AUC ↑ | PR-AUC ↑ |
| --- | ---: | ---: | ---: |
| Search | 0.169025 | 0.940472 | 0.916294 |
| Hidden Confirmation | 0.164320 | 0.941714 | 0.918626 |
| 공식 Holdout | **0.164587** | **0.943372** | **0.921130** |
| 공식 `deposit_type` 범주별 과거 비율 규칙 | **0.251570** |  |  |
| 전달 기록의 사람 상위 모델 | 0.1522 | 0.9533 |  |

공식 비용은 규칙 대비 **34.6%** 낮았고 최종 판단은 `deploy_ml`이었다. 사람 비교는 같은 행·입력·비용으로 점수를 낸 원본이 미확인이다. 도심·리조트 구간 점수와 실제 전화 효과는 보고서에서 확인되지 않았다. 보고서는 전화 선택 시각과 당시 장부 판본, 팀장 순위, 취소 이벤트와 실제 객실 이용 기록을 요청했다.

Upgrade M의 개선 배경에는 승인 입력 3개를 스스로 제외한 모델 설계, 전송 실패와 AST 오탐이 있다. 실행 상태에는 `transport_not_completed` 8건과 `requests`·`query` 지역 변수의 `unsafe_name` 거절이 남았다. 42~49턴 타임아웃이라는 세부 원인은 전달 기록이며, 저장된 요약의 전송 상태로는 타임아웃 종류를 확정하기 어렵다. 앞선 `run1`·`run3`은 `design_splits`에서, `run2`는 `intake`에서 실패했다. 특성 목록과 성적은 `var/experiments/step10_hotel_booking_full_e2e/run4/05_splits/recipe.json`, `07_design_run/orchestration_state.json`, `07_design_run/confirmation/`의 후보 코드·성적표와 `08_report/customer_report.json`에 있다.

### 신용카드 연체 · Step 11 실제 고객 상담

고객은 현재 연체 고객이 3개월 뒤 얼마나 미납할지 알고 싶어 했다. 제공 자료의 개발 24,000행 요약에 납부 상태·청구액·납부액·`default_next_month`는 있었지만, 시점별 미납 잔액이나 3개월 뒤 미납 총액은 없었다. 청구액에서 납부액을 뺀 값도 미납 잔액으로 사용하지 않기로 했다.

고객은 `rule_first`로 **과거 기준월에 연체 중이던 고객을 고정하고, 같은 고객이 이어지는 3개월에 실제 낸 돈을 합산**하는 방향을 수락했다. 납부 상태 코드와 월 순서, 단위와 0의 뜻을 확인한 뒤 계산하는 조건이다. 학습·평가·실제 합산 금액 결과는 없다. `var/experiments/step11_live_human_credit_card/live_session/02_consultation/human_agreed_handoff.json`에 수락이 남아 있다.

### 미국 항공편 · v3.4와 기존 승인 모델의 외부 비교

앞선 사례와 달리 v3.4 흐름으로 [미국 교통통계국(BTS) 운항 자료](https://transtats.bts.gov/TableInfo.asp?QO_fu146_anzr=b0-gvzr&V0s1_b0yB=D&gnoyr_VQ=FGJ)의 게이트 간 소요 시간을 예측했다. 개발 자료는 2024년 2월 중 22일간 218,439편이다. 3월 1~6일 4개 항공사에서 개발 자료와 9개 입력값이 모두 같은 6,485편을 제외하고 57,544편을 비교했다. v3.3은 승인 모델을 재학습 없이 적용했다. AutoGluon은 GBM·CAT·XGB와 가중 앙상블로 제한했다.

| 평균 절대 오차(분) ↓ | 시간표 | CatBoost | AutoGluon | v3.3 | v3.4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 전체 57,544편 | 11.965 | 9.052 | 8.928 | **8.752** | 8.799 |
| 출발 지연 15분 이상 10,887편 | 13.190 | 10.789 | 10.609 | **10.474** | 10.500 |

v3.4는 시간표보다 정확했지만 v3.3보다 전체 오차가 편당 **2.83초** 컸다. 6일 모두 v3.3의 일별 오차가 더 작았다. 운영 적용 판단은 보류한다. 다른 시기의 독립 자료와 실제 출발 지연 정보의 수신 시각, 당시 시간표 판본을 확인해야 한다.

Codex CLI로 서비스와 모의 고객 모두 `gpt-6.3-astra`·`high`를 지정했다. 응답에 모델명은 없었다. 약 28분 14초 동안 전체 44회·1,275,680토큰, 설계 29회·950,165토큰을 썼다. v3.3 실행 대비 전체 토큰은 **13.9% 감소**했고 설계 토큰은 **6.4% 증가**했다. 상담 검증 재시도는 없었다. 빠른 평가 7건 성공·1건 시간 초과, 전체 Search 3건 성공 후 연구자가 스스로 종료했다.

탐색 중 `TypeError`가 7회 발생했다. 실행 이후 `lab.residuals`의 수치형 처리를 수정해 합성 자료와 Search 복제본에서 재검증했다. 위 성적과 토큰은 수정 전 기록이다. 최종 테스트는 2,520개 통과·1개 건너뜀이다. 다음 실행에서 수정 후 탐색 실패와 설계 토큰이 함께 줄었는지 확인한다.

후속 수정 `v3.4-search-lab.2`에서는 첫 설계 요청에 온톨로지 근거를 함께 싣고 이후에는 주의사항을 유지하면서 필요한 근거를 줄 단위로 다시 읽는다. 모델과 기존 규칙의 폴드별 점수를 전체 검증 직후 전달하고, 문자열 연산 오류와 잘못된 집계값을 구분해 수정 방법을 알려 준다. 고객 보고서는 합의한 단위와 실제 비교 기준을 사용한다.

기존 항공편 연구의 29개 상태를 고정해 복원한 Codex CLI 입력 본문은 1,688,994바이트에서 1,150,375바이트로 31.9% 줄었다. 원실행 기록과 복원값의 차이는 총 24바이트다. 같은 설정으로 17·20번째 요청만 다시 보냈을 때 입력 토큰 합계는 61,653개에서 51,169개로 17.0% 줄었다. 응답 형식까지 검증했으며 실제 후속 분석과 재학습은 수행하지 않았다. 전체 실행 비용이나 모델 정확도 개선으로 해석하지 않는다.

## 4. 다음 담당자가 실행하는 방법

### 설치와 검증

Windows PowerShell과 CPython 3.11 기준이다. 저장소 경로를 짧게 두면 여러 겹의 실행 기록을 만들 때 경로 길이 문제를 줄일 수 있다. 이미 작업본이 있으면 그 루트에서 시작한다.

```powershell
git clone https://github.com/hoin1357/AutoML.git C:\work\AutoML
Set-Location -LiteralPath 'C:\work\AutoML'
.\scripts\setup.ps1
$labPython = '.\.venv\Scripts\python.exe'
& $labPython -m harness doctor
& $labPython -m harness prompts validate
& $labPython -m pytest -q tests/local/test_customer_report_export.py
.\scripts\smoke.ps1
& $labPython -m pytest -q
```

`setup.ps1`은 `.[dev,api,research,model-lab]`을 편집 가능 설치한다. `smoke.ps1`은 Windows 실행기, 주요 CLI, 프롬프트와 통합 흐름을 검사한다. 다른 Python은 `-Python 'C:\경로\python.exe'`로 지정한다. 다른 폴더에서 실행할 때 `HARNESS_PROJECT_ROOT`는 `pyproject.toml`과 `prompts/manifest.json`이 있는 저장소 루트를 가리킨다. OpenAI API를 쓸 때는 `OPENAI_API_KEY`를 환경변수나 `.env.local`에 설정한다. Codex CLI를 쓸 때는 `codex login` 후 `--provider codex-cli`를 지정한다. [설치 스크립트](../scripts/setup.ps1) · [스모크 스크립트](../scripts/smoke.ps1) · [경로 확인](../src/harness/paths.py)

### 전체 실행과 보고서 재생성

아래 예시는 저장소에 있는 은행 마케팅 CSV, 고객 카드와 설정을 사용한다. `--output-dir`는 새 폴더 또는 빈 폴더여야 한다. 연결한 계정에서 쓸 수 있는 모델과 추론 수준을 지정한다. [다른 벤치마크 입력과 설정](../benchmarks/README.md)

```powershell
$labPython = '.\.venv\Scripts\python.exe'
$dataFile = 'benchmarks/datasets/uci_bank_marketing.csv'
$customerCard = 'benchmarks/configs/uci_bank_customer.json'
$pipelineConfig = 'benchmarks/configs/uci_bank_config.json'
$runOutput = 'var/benchmark-uci-bank'
& $labPython -m harness run-pipeline `
    --data $dataFile --customer-card $customerCard --config $pipelineConfig `
    --output-dir $runOutput --provider codex-cli --model gpt-6.2-sol --reasoning-effort ultra `
    --customer-provider codex-cli --customer-model gpt-6.1-terra --customer-reasoning-effort max --no-public-data --skip-holdout

& $labPython -m harness customer-report `
    --input "$runOutput/08_report/customer_report.json" `
    --md "$runOutput/08_report/customer_report_review.md"
```

- 실제 고객은 [AutoML.cmd](../AutoML.cmd) 또는 `--interactive`로 시작한다. 원래 상담 영수증·대화를 포함한 고객 합의에는 `--agreement`를 쓴다. 다중 원천은 `--sources` JSON과 `--primary-table`을 사용한다. 벤치마크는 `--no-public-data`로 실행한다. `--offline`은 원격 LLM도 막아 로컬 모의 응답으로만 검증할 수 있다.
- OpenAI API로 실행하려면 두 provider를 `openai`로 바꾼다. Codex CLI 실행 파일은 PATH에서 자동으로 찾는다. Windows에서는 `Get-Command codex.exe`로 위치를 확인할 수 있다. PATH에 없으면 설치한 실행 파일의 절대경로를 `--codex-executable`에 전달한다. [Codex 전송 코드](../src/harness/broker/codex_transport.py)
- 봉인 자료가 이미 있으면 `--data`에 개발 자료를, `--holdout`에 보류 CSV를 전달한다. 등록된 SHA-256이나 시간순 경계가 있으면 `--holdout-sha256`, `--holdout-start`를 전달한다. 실제 LLM을 사용하는 공식 최종평가는 Studio로 실행한다. 통합 CLI는 개발 검증 전용으로 `--skip-holdout`을 지정한다. 별도 단계별 도구를 쓰는 운영자는 확정된 `ready_for_holdout.json`의 `run_dir`로 `model-lab referee-evaluate --run-dir ... --holdout ...`을 실행할 수 있다. 규칙 평가는 단계별 CLI에서 `--approve-rule`이 필요하다.
- 단계별로 이어갈 때 `model-lab build-package`, `model-lab design-splits`, `ontology explore-search`, `model-lab design-run`을 쓴다. 설계 재개는 동일 입력·출력에 `--resume`을 붙인다. `--timeout-seconds`는 LLM 요청 제한이다. 후보 학습 제한은 실행 계약의 `timeout`이다. [개별 실행 예시](../README.md#단계별-실행) · [Model Lab 명령](model-lab.md)

### 다음 비교 실행

| 순서 | 시작점 | 완료 기준 |
| --- | --- | --- |
| Hotel Booking `run5` | 체크인 전에 쓸 수 있다고 승인한 24개 입력으로 첫 후보를 만든다. `reservation_status`·`reservation_status_date`·`booking_id`는 예측 입력에서 제외한다. 비용은 헛경보 2, 놓침 1로 고정한다. | [중복 입력을 묶은 새 분할](../benchmarks/README.md)에서 21개와 24개 입력을 Search로 비교한다. 선정한 한 후보만 Confirmation에 올린다. 기존 run4와 전달 기록의 비용 **0.1522**, ROC-AUC **0.9533**은 같은 분할에서 재평가하기 전까지 참고값으로 둔다. |
| Credit Card `default_next_month` 전체 흐름 | Step 11의 과거 납부액 규칙과 별개의 목표다. 30,000명 자료로 다음 달 미납 여부를 어디에 쓸지 고객과 합의하고 평가 범위와 실수 비용을 고정한다. | 상담부터 한국어 보고서까지 새 실행 기록을 남긴다. 사람의 공개 Kaggle 솔루션을 동일한 승인 입력·분할·지표로 재평가해 봉인 성적을 비교한다. |
| GMSC 150,000행 8코어 | 10개 승인 특성으로 시작한다. `DebtRatio`와 회전 신용 한도 사용률의 높은 값은 Search에서 남김·변환·제외를 비교한다. 후보 학습 제한과 8개 워커 스레드를 실행 전에 기록한다. | 동일 입력·분할에서 사람 모델과 공식 ROC-AUC를 비교한다. 전달 기록의 **0.8669**를 비교 목표로 둔다. 최종 다시 맞추기, 재현성, 확인 평가를 통과한 후보의 독립 점수와 시간·실패 원인을 기록한다. |
