# 온톨로지 기반 Model Lab

상담 LLM이 결정의 대상·시점·행동·비용과 중요한 구간을 고객과 합의합니다. Model Lab은 검토한 레시피로 원천을 가공하고 회귀, 이진·다중클래스 분류, 용량 제한 순위를 평가합니다. 데이터 형식과 분할, 합의된 수치 기준은 후보를 평가하기 전에 고정합니다. [상담과 온톨로지 지침](service-ontology-research.md)

`harness run-pipeline`은 보류 분리부터 고객 보고서까지 실행합니다. 아래 명령은 단계별 결과나 계약을 직접 준비해 실행할 때 사용합니다. [전체 흐름 실행 예시](../README.md#전체-흐름-실행)

통합 실행은 `08_report/customer_report.json`에 제한된 수의 비식별 오차 예시를 내보낼 수 있습니다. 제외하려면 `--config` JSON에 `"release_error_examples": false`를 지정합니다. 단계별 실행에서 쓰는 심판 레시피는 기본으로 예시를 내보내지 않습니다.

## 연구 방식과 후보 비교

`run-pipeline`과 `model-lab design-run`은 `--research-mode`로 연구 방식을 고릅니다. 처음에는 온톨로지 AI가 가설을 세우고 Search에서 근거와 반례를 찾습니다.

| 방식 | 모델 설계 순서 |
| --- | --- |
| `guided` · 단계별 연구 B | 기본값입니다. 한 연구자가 현장 가설과 비교 기준부터 살펴보고, 약한 구간과 서로 다른 원리의 후보를 검토합니다. |
| `team` · 세 관점 비교 C | 같은 모델에 현장·통계·머신러닝 관점별로 첫 후보를 따로 요청합니다. 각 요청은 다른 제안과 평가 결과를 볼 수 없습니다. 이후에는 세 제안과 Search 결과를 함께 검토합니다. |
| `legacy` · 기존 자율 연구 | 독립 제안이나 호스트의 추가 비교 없이 기존 자율 탐색을 진행합니다. |

세 관점 비교는 같은 시간·토큰·후보 수 한도를 공유합니다. 첫 제안 세 번과 공동 검토를 진행할 여유가 없으면 단계별 연구로 전환합니다. B와 C에서는 같은 Search 폴드가 두 개 이상 있고 적격 단일 후보의 점수에 개선 여지가 있으면 최대 세 후보를 추가 평가합니다. 단일 모델 보정, 다른 후보와의 동등 가중 평균, 평균 후 보정입니다. 적합한 짝이 없으면 단일 모델 보정만 시도합니다. 이미 접수한 배치, 후보 수 한도와 최종 확인에 필요한 예상 시간을 고려합니다. 이 비교에는 LLM을 추가 호출하지 않습니다.

이진 분류는 기본으로 sigmoid, 회귀는 잔차 중앙값으로 보정합니다. 연구자는 `experiment`에 `{"members":["ID1","ID2"],"weighting":"learned","calibration":"temperature"}`처럼 안전 검사를 통과한 전체 Search 후보를 지정할 수 있습니다. 단일 보정은 ID 하나, 결합은 두세 개를 씁니다. 학습형 가중치와 보정은 각 학습 폴드 내부의 검증 예측으로 맞춥니다. 별도 코호트 시각이 있으면 내부 분할에 필요한 시각이 공개되지 않아 고정 평균만 사용합니다.

모든 후보를 동일한 주 지표와 통과 기준으로 비교합니다. 자동 추가 후보는 주 지표가 엄격히 나아진 경우에만 선택합니다. 확인 평가에는 한 개만 올립니다. `07_design_run/design_result.json`의 `research`에서 실제 모드와 전환 사유, 비교 기준(`reference`), 각 후보의 주 점수·최악 폴드·생략 사유(`comparisons`)를 확인할 수 있습니다.

### 학습 범위와 평가 대상

- 학습에는 전체 학습 행을 사용하면서 특정 집단을 평가하려면 실행 설정에서 승인된 입력 열로 `slice_specs`를 사전 등록하고 `primary_slice_id`로 한 구간을 지정합니다. 회귀와 처리 건수 제한이 없는 이진 분류에서 지원합니다. 신규 CSV에 승인 범위 밖의 행이 있으면 예측을 거절합니다.
- `auxiliary_target_cols`는 시간순 분할이 없는 데이터에서만 사용할 수 있습니다. 주 정답과 같은 표에 있고 상담과 온톨로지에서 결과로 확인한 수치 열을 지정합니다. 직접 작성한 Python 후보의 `fit`에서만 보조 결과를 볼 수 있고 `predict`와 일반 피처 처리에서는 제외합니다. 예를 들어 득실차를 먼저 학습해 승리 확률로 바꾸는 실험을 할 수 있습니다.

## 분할에서 모델 설계까지

`model-lab prepare-data`는 검토한 원천 명세로 데이터를 가공합니다. `model-lab build-package`는 1차 온톨로지와 고객 합의를 검증합니다. `model-lab design-splits`는 고객이 중요하게 보는 오차와 구간을 반영해 Search, Hidden Confirmation, Final Holdout을 확정합니다.

회귀에서 과소·과대 비용이 각각 1이면 평균 절대오차(MAE)와 가중 비용의 점수가 같습니다. 프로그램은 둘을 같은 조건으로 처리하고 등록된 평가 기준을 유지합니다. 비용이 각각 2이면 점수가 두 배가 되므로 MAE와 구분합니다. 고정된 비용과 지표가 충돌하면 분할 설계 LLM을 호출하기 전에 사유를 알립니다.

`ontology explore-search`는 2차 온톨로지에 Search EDA 관찰과 근거를 남깁니다. `model-lab design-run --search-eda <결과 폴더>`는 계약과 일치하는 EDA 결과를 사용합니다. 모델 설계의 `explore_workspace`는 격리된 `search_workspace`에서 승인된 열과 Search 행을 담은 `search_data.csv`, 온톨로지, 공개 계약 필드, 후보의 Search 예측과 집계를 확인합니다. 확인·보류 성적은 모델 설계 문맥에 전달하지 않습니다.

`screen_candidate`는 가설을 빠르게 비교하고 `submit_candidate`는 전체 Search 폴드를 평가합니다. 확인 평가에는 전체 Search를 통과한 후보를 한 개 선정합니다. 후보가 통과하면 `ready_for_holdout`, 규칙을 권고하면 `deploy_rule`, 자료가 더 필요하면 `needs_enrichment`로 기록합니다.

`run-pipeline`과 `model-lab design-run`에서 모델 설계 예산을 `--max-runtime-seconds 86400 --max-tokens 1000000`으로 기본 설정합니다. 상담, 온톨로지, 분할 설계, Search EDA, 최종 봉인 평가에는 이 예산을 적용하지 않습니다. 설계 AI는 예산을 다 쓰기 전에 종료할 수 있습니다. 이때도 확인 검증과 봉인 평가 조건을 그대로 적용합니다.

설계 요청을 보내기 전에 남은 예산과 요청 크기를 확인합니다. 응답 후에는 재시도와 잘못된 응답까지 포함해 실제 입력·출력 토큰을 합산합니다. 사용량이 없으면 요청과 수신한 응답의 UTF-8 바이트 수로 추정합니다. `design-run --resume`에서도 사용량을 이어서 계산합니다.

**Codex CLI는 공급자 측에서 응답 길이를 남은 토큰 수로 강제 제한하지 않습니다.** 기본 100만 토큰은 다음 설계 요청을 보낼지 판단하는 기준입니다. 마지막 응답으로 한도를 넘을 수 있으며 이미 시작한 작업도 시간 한도를 넘길 수 있습니다.

`budget_signal.likely_last_turn`은 남은 시간·토큰·턴 수와 지금까지의 턴당 평균 사용량으로 다음 요청이 어려울 수 있음을 알립니다. 이 신호만으로 연구를 끝내거나 후보를 채택하지 않습니다. 전송할 문맥이 토큰 한도에 가까우면 `decision_summary_only`로 고객 합의, 평가 조건, 현재 성과, 연구 노트와 예산을 우선 전달합니다.

턴·후보·누적 실패·빠른 평가·탐색·조회 횟수는 기본 `None`입니다. `design-run`의 `--max-turns`, `--max-candidates` 등으로 제한할 수 있습니다. 기본값은 연속 실패 8회 중단과 라이브러리 요청 10회입니다. `request_library`는 승인 목록에 있는 배포판의 설치를 요청할 수 있습니다. 설치는 기본 허용이며 `design-run --no-allow-library-install`로 끌 수 있습니다.

### 통합 실행의 LLM 사용량

`run-pipeline`이 기록하는 전체 사용량과 모델 설계 예산은 범위가 다릅니다. `pipeline_summary.json`의 `llm_usage.total`은 모의 고객을 포함한 전체 호출, `llm_usage.by_schema`는 응답 형식별 집계, `stages.<단계>.llm_usage`는 단계별 집계입니다. `llm_attempts.jsonl`에는 재시도를 포함해 전송 시도마다 한 줄씩 남습니다.

- `tokens`는 입력과 출력의 합입니다. 캐시 입력과 추론 출력은 이미 포함되어 있습니다. 사용량이 하나라도 빠지면 합계는 `null`입니다. 이때 `known_tokens`는 확인된 부분합이고 `unknown_usage_calls`는 사용량이 불완전한 호출 수입니다.
- `failed_calls`는 전송 실패 횟수이고 `seconds`는 응답 대기 시간의 합입니다. `message_bytes`는 메시지 본문, `request_bytes`는 CLI 프롬프트 또는 API 입력 배열의 UTF-8 크기입니다. `original_schema_bytes`와 `schema_bytes`로 출력 스키마의 축약 전후 크기를 비교합니다. 바이트 수와 토큰 수는 단위가 다릅니다.

Studio는 실제 Codex CLI 요청마다 새 임시 세션을 엽니다. 전송 기록의 `dispatch`에는 프로젝트 ID와 요청한 모델·추론 수준이, `provider_request_sha256`에는 CLI가 반환한 세션 식별자의 해시가 남습니다. 원문 대화나 실행 경로는 이 기록에 포함하지 않습니다. 요청 설정은 공급자가 확인한 모델명이 아닙니다.

요청 전 취소는 호출 수에 넣지 않습니다. 응답 직후 취소되면 확인된 사용량부터 기록합니다. 전송 중 종료되거나 사용량이 누락되면 자동 재호출과 같은 연구의 수동 재개를 막습니다. 이미 저장된 독립 평가가 있어도 확인되지 않은 비용을 0으로 표시하거나 실험 전체를 검증 통과로 처리하지 않습니다.

## 고정 심판과 자유 주방

자유 주방은 모델 설계 AI가 작성한 `candidate_pipeline.py`를 격리 프로세스에서 실행합니다. 고정 심판은 학습·검증 분할, 입력 시점, 평가지표, 단순 규칙 비교와 보류 채점을 맡습니다. 이 경로는 회귀, 이진 분류, 다중클래스 분류, 순위를 지원합니다. 아래의 온톨로지 기반 명령도 계속 사용할 수 있습니다.

### Search에서 오차 분석하기

`explore_workspace`의 `run_python`에서 Search 예측을 분석합니다. 회귀 예측이나 0·1 이진 분류의 양성 확률이면 `lab.residuals`로 실제값에서 예측값을 뺀 잔차와 절대 오차를 얻습니다. 아래 `후보ID`는 같은 실행의 실제 `bundle_id`로 바꿉니다. 원본 행은 작업공간에 두고 `emit`으로 표본 수와 수치 집계를 한 번만 출력합니다.

```python
df = lab.residuals('후보ID')
emit(len(df), mae=df.abs_error.mean(), under_rate=(df.residual > 0).mean())
```

`lab.error_summary('후보ID')`는 전체와 오차가 큰 폴드의 집계를, `lab.compare_features('기준ID', '변경ID')`는 같은 Search 행에서 두 후보의 오차 차이를 출력합니다. 각각 별도로 실행합니다. `mae_gain`이 양수이면 두 번째 후보의 평균 절대 오차가 더 작습니다. 이 차이만으로 조치의 인과 효과를 판단할 수 없습니다.

Search EDA에서 `tool-03.group_mae`처럼 실행한 도구와 지표를 인용하면 프로그램이 실제 출력값과 표본 수를 전달합니다. 임의의 Python 코드로 계산한 숫자는 각 값의 출처, 계산식의 타당성, 해석까지 보장할 수 없습니다. 중요한 관찰은 해당 집계 코드와 입력 범위를 함께 확인합니다.

### 후보 작성

`screen_candidate`와 `submit_candidate` 모두 `experiment`에 JSON 문자열을 받습니다. 같은 실행에서 빠른 평가를 거친 표준 후보를 전체 Search에 올리면서 `backlog`를 뺐을 때의 차이를 함께 비교하는 예입니다. 아래는 문자열로 변환하기 전의 값입니다.

```json
{
  "shared": {"parent_bundle_id": "후보ID"},
  "experiments": [{}, {"remove_features": ["backlog"]}]
}
```

한 요청의 `experiments`는 같은 평가 단계에서 차례로 실행합니다. 항목별 설정이 `shared`보다 우선하며 `params`는 키별로 합칩니다. `last_batch.results`에는 1부터 시작하는 순번, 상태와 산출된 점수가 남습니다. 한 후보의 `param_grid`는 학습 폴드 안에서 조합을 고르는 용도입니다.

`parent_bundle_id`만 보내면 원래 코드를 재사용합니다. 표준 후보의 직접 입력은 `remove_features`로 일부를 빼거나 `feature_cols`로 교체합니다. 파생 열은 `feature_transform(frame, context)` 함수로 만듭니다. 이 함수와 이력에서 같은 열을 사용하는지도 따로 확인합니다.

자유 설계 후보는 `{"parent_bundle_id":"실제 ID","edits":[["depth=6","depth=7"]]}`처럼 변경할 부분만 보낼 수 있습니다. 각 문자열은 같은 원본에서 정확히 한 번 일치해야 하며 수정 범위가 겹치면 해당 후보만 거절합니다. 프로그램이 수정한 모듈 전체를 다시 검사합니다. 필요하면 전체 코드를 새로 제출할 수 있습니다. [실험 예시와 제약](../src/harness/model_lab/candidates/README.md)

연구자는 다음 판단에 필요한 근거와 가설, 실패한 시도와 다음 계획을 `research_note`에 1,200자까지 남깁니다. 새 노트가 이전 내용을 대체하고 `null`은 기존 내용을 유지합니다.

프로그램은 최근 피드백 8건에서 읽은 관찰과 검사한 후보 코드를 찾아 비교할 때 `research_memory`에 각각 최대 하나씩 담습니다. 빠른 평가 뒤에는 연구자가 확인했던 전체 Search 선두의 ID와 코드 해시가 여전히 일치할 때 그 코드를 유지합니다. 자유 설계 코드는 이때 프로그램이 덧붙인 부분을 제외하고 전달합니다. 관찰은 2 KiB, 조립한 코드는 8 KiB까지 유지하며 토큰이 부족하면 이 항목부터 뺍니다. 원문과 상세 결과는 `read_file`과 `inspect_candidate`로 다시 조회할 수 있습니다.

후보 모듈에는 `fit(train_df, target_col, context)`와 `predict(eval_df, model_state, context)`를 작성합니다. 모델 설계 LLM은 전체 Python 코드를 `source_code`에 담습니다. `pip install -e '.[model-lab]'`로 설치한 `mlkit`의 도구는 `from mlkit import ...`로 재사용합니다. 채점 행에 정답 열을 넘기지 않습니다. 두 함수는 업무 유형과 열 정보인 `task`, `target_col`, `origin_col`, `group_col`, `classes`, `capacity`, `seed`를 `context`에서 읽을 수 있습니다. 시점이 있는 작업의 `predict`에 넘기는 `history_df`에는 해당 원점까지 입력이 공개됐고 해당 원점 전에 정답이 확정된 행만 들어갑니다. 보류 채점 중에는 개발 자료만 이력으로 사용합니다. `history_max_origins`를 지정하면 최근 원점 수만큼 이력을 제공하며 `0`이면 같은 열을 가진 빈 이력을 제공합니다. 생략하면 조건에 맞는 이력을 모두 제공합니다.

```python
from mlkit import ModularPipeline, predict_modular_pipeline


def fit(train_df, target_col, context):
    pipeline = ModularPipeline("regression", ["workload", "backlog"], estimator_id="linear_regularized")
    return pipeline.fit(train_df, target_col, context)


def predict(eval_df, model_state, context):
    return predict_modular_pipeline(eval_df, model_state, context)
```

예측은 입력 행과 같은 순서로 반환합니다. 회귀는 원래 단위의 수치, 이진 분류는 양성 클래스 확률, 다중클래스는 `context["classes"]` 순서대로 한 행에 클래스별 확률을 반환합니다. 순위는 값이 클수록 우선하는 점수를 반환합니다. 인코더, 결측 처리, 앙상블, 보정, 타깃 변환은 설치된 허용 라이브러리로 구성할 수 있습니다. 반환한 모델 상태는 자유 주방이 Joblib으로 저장했다가 새 프로세스에서 다시 읽습니다. 난수에는 `context["seed"]`를 사용합니다. 후보의 파일 접근, 네트워크, 외부 실행은 허용하지 않습니다.

### 레시피와 입력 파일

개발 CSV와 보류 CSV를 별도로 보관합니다. 평가 담당자가 개발을 시작하기 전에 보류 파일의 SHA-256을 준비합니다. 고정 심판은 첫 개발 실행에서 이 해시에 레시피 설정과 개발 CSV의 SHA-256을 묶어 등록합니다. 같은 보류 파일을 쓰는 다음 후보도 같은 설정과 개발 자료를 사용합니다. `feature_cols`로 결정에 사용할 열을 지정할 수 있습니다. 운영자는 입력이 실제로 공개된 시각과 파생 열을 만드는 데 쓰인 원천을 확인해 등록합니다. 아래 레시피의 날짜, 합격선과 해시는 승인된 값으로 바꿉니다.

```json
{
  "task": "regression",
  "target_col": "completed_work",
  "split_mode": "chronological",
  "origin_col": "decision_on",
  "target_on_col": "settled_on",
  "available_on_col": "published_on",
  "holdout_start": "2026-06-01",
  "folds": [
    {"train_end": "2026-03-31", "validation_start": "2026-04-01", "validation_end": "2026-04-30"},
    {"train_end": "2026-04-30", "validation_start": "2026-05-01", "validation_end": "2026-05-31"}
  ],
  "feature_cols": ["workload", "backlog", "forecast"],
  "feature_subsets": {"internal_only": ["workload", "backlog"]},
  "gate": {"mean_max": 10, "worst_max": 15, "min_gain": 1},
  "holdout_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "seed": 42
}
```

- 날짜 자료에는 `chronological`을 사용합니다. `train.target_on <= fold.train_end < fold.validation_start <= eval.origin <= fold.validation_end < holdout_start`를 검사합니다. `available_on_col`을 생략하면 원점을 행의 가용 시각으로 봅니다. 특성마다 발표 시간이 다르면 `feature_available_on`에 특성 열과 해당 시각 열을 매핑합니다. 행과 특성의 가용 시각을 둘 다 제공하면 둘 다 해당 원점까지 공개되어야 합니다.
- 실제 가용 시각 열을 등록하면 `tier_1_observed_available_at`을 기록합니다. 가용 시각 열이 없는 CSV에서 `tier_2_csv_conservative_lag`를 명시하면 `conservative_lag_assumption`도 입력합니다. 고객에게 제공하는 `report.json`과 `evaluation.json`에 시점 가정과 사후 정정 이력 미보유를 표기합니다.
- 확인 폴드를 쓰려면 `confirmation_folds`를 `folds`와 같은 형식으로 등록합니다. 확인 검증 구간은 탐색 검증 구간 다음에 오며 `holdout_start` 전에 끝나야 합니다. 심판은 탐색에서 고른 후보가 확인 폴드에서도 사전 기준을 충족해야 `deploy_ml`을 발급합니다.
- 날짜 없는 분류는 `stratified_kfold`를 쓸 수 있습니다. 같은 개체의 행을 한 폴드에 두려면 `group_kfold`와 `group_col`을 씁니다. 이때 개발과 보류의 그룹도 서로 달라야 합니다. 정적 분할의 `n_splits` 기본값은 3입니다. 이진 분류의 클래스 순서는 음성, 양성입니다. 다중클래스는 등록한 `classes` 순서를 따릅니다.
- `stratified_kfold`에서 `confirmation_fraction`에 0과 1 사이의 비율을 등록하면 개발 데이터 일부를 `seed`로 층화 분리합니다. 탐색 학습, 검증, 누수 검사는 나머지 행으로 수행합니다. 탐색을 통과한 후보는 같은 탐색 데이터로 학습한 뒤 분리한 확인 데이터에서 사전 기준을 충족해야 합니다.
- `row_id_col`에 고유한 행 ID 열을 등록할 수 있습니다. 심판은 이 열을 후보에 전달하지 않으며 개발과 보류 자료의 ID가 겹치는지 검사합니다.
- `feature_subsets`에 이름과 특성 열 목록을 등록하면 각 묶음의 아블레이션을 전체 입력과 같은 폴드에서 실행합니다. 현행 단순 규칙의 점수나 예측 클래스가 입력 열에 있으면 열 이름 목록을 `rule_baselines`에 등록합니다. 순위의 `capacity`는 원점 또는 그룹당 상위 K개입니다.
- 이진 분류의 `miss_cost`와 `false_alarm_cost`는 경보 임계값을 정하는 데 씁니다. 시점 과제의 ML은 각 학습 구간을 다시 시간순으로 나눠 앞 구간에서 학습하고 뒤 구간의 점수와 정답으로 임계값을 선택합니다. 정적 과제와 단순 규칙은 학습 자료의 예측 점수로 선택합니다.
- `gate`와 `secondary_gates`는 선택 항목입니다. `mean_max`와 `worst_max`는 기본 지표가 회귀의 MAE, 이진 분류의 Brier, 다중 분류의 로그 손실일 때 상한을 정합니다. 순위의 `mean_min`과 `worst_min`은 기본 지표인 평균 NDCG와 최악 원점 포착률에 하한을 둡니다. 합의한 `objective_spec`이 있으면 해당 지표의 방향과 평균·최악 집계를 따릅니다. 최강 단순 규칙 대비 개선폭은 기본적으로 양수여야 합니다. `min_gain`에 양수를 지정하면 그 값 이상이어야 하며, 성능 기준과 함께 `min_gain: 0`을 지정한 기존 계약은 동률을 허용합니다.

### 실행과 다음 후보 개선

자유 주방은 `HARNESS_KITCHEN_BACKEND=auto`가 기본이며, Windows에서는 `windows_guarded`, Linux에서는 `linux_bwrap`을 선택합니다. 레시피의 `timeout`은 초 단위이며 기본값은 120초입니다. 최종 모델 학습과 임계값 보정의 워커 한도는 `timeout`의 최소 2.5배입니다. Search의 가장 큰 학습 폴드 대비 최종 학습 행 수 비율이 2.5보다 크면 그 비율을 적용합니다. 보호 기능이 시작되지 않으면 후보 실행을 중단합니다.

Windows에서는 현재 실행 중인 `.venv` Python을 그대로 사용하므로 WSL2와 Bubblewrap이 필요 없습니다. Job Object는 워커 프로세스를 1개로 제한하고, 프로세스·Job 메모리를 각각 기본 4 GiB로 제한하며, 부모 종료 시 워커를 정리합니다. 저수준 `run_windows_worker(..., memory_limit_bytes=...)`로 메모리 한도를 바꿀 수 있습니다. Windows venv 실행기가 별도 Python 자식을 만드는 경우 실제 워커 PID를 받아 Job에 할당한 뒤에만 후보 입력을 전달합니다. 생성·설정·할당 실패 시 보호 없는 실행으로 전환하지 않습니다.

실행별 시스템 TEMP 폴더에 `work/`, `tmp/`, `mlkit/`을 만들고, 허용된 구성요소와 전용 초기화 파일을 복사합니다. 환경변수는 Windows 실행에 필요한 항목과 워커 스레드 설정만 전달합니다. 호스트 API 키와 `HARNESS_*` 변수는 전달하지 않습니다. `-I -s -S -P -B -X utf8`로 실행하며, `sys.path`는 최소 컴포넌트·표준 라이브러리·설치 패키지 경로로 구성합니다. `.pth`와 editable 설치 초기화는 실행하지 않습니다. 응답 파이프는 128 MiB를 넘으면 즉시 종료합니다. `PYTHONHASHSEED=0`은 환경에 넣지만 CPython의 `-I`가 이를 무시하므로 해시 순서는 보장하지 않습니다. 실제 모델 결정성은 새 프로세스 재로딩과 referee 재현성 검사로 확인합니다.

정식 평가와 빠른 스크리닝의 기본 스레드 수는 `min(8, 사용 가능한 논리 CPU 수)`입니다. 호스트의 `HARNESS_WORKER_THREADS`에 정수를 지정하면 1부터 사용 가능한 논리 CPU 수까지로 제한해 적용합니다. 값이 비어 있거나 정수가 아니면 기본값을 사용합니다. 워커는 계산된 값을 `MODEL_LAB_NUM_THREADS`로 받습니다.

Windows 백엔드는 **통제된 개인/실험 환경용 보호 실행기이며 OS 계정/컨테이너 수준 멀티테넌트 샌드박스가 아닙니다.** AST 검증과 audit hook으로 프로세스·네트워크·레지스트리 접근을 제한하지만, 파일 시스템 namespace나 네이티브 확장 코드의 OS 접근을 격리하지는 않습니다. `dateutil`의 Windows 시간대 정보는 Job 할당 후 audit hook 설치 전에 초기화합니다. 후보 실행 중에는 `winreg.*`를 차단합니다. 현재 보호 목록은 `harness.model_lab.runtime.backend_info()`로 확인합니다.

Linux의 `linux_bwrap`은 기존 Bubblewrap(`bwrap`)의 프로세스·파일 시스템·네트워크 격리와 읽기 전용 라이브러리 마운트를 유지합니다. Windows에서 선택적으로 WSL2를 쓰려면 `HARNESS_KITCHEN_BACKEND=linux_bwrap`을 설정하고, 배포판에 Bubblewrap과 Linux Python을 준비합니다. `HARNESS_KITCHEN_WSL_DISTRO`로 배포판을, `HARNESS_KITCHEN_PYTHON`으로 Linux Python 절대경로를 지정합니다. Python 환경에는 `numpy`, `pandas`, `joblib`과 후보가 고른 허용 라이브러리가 필요하며, Windows와 Linux의 pandas 버전은 호환되어야 합니다. Linux에서 직접 실행하면 기본으로 현재 Python을 사용합니다.

```powershell
python -m harness model-lab referee-run --candidate candidate_pipeline.py --recipe referee-recipe.json --development development.csv --output-dir referee-run-1
python -m harness model-lab referee-feedback --run-dir referee-run-1
python -m harness model-lab referee-evaluate --run-dir referee-run-1 --holdout evaluator/holdout.csv
```

`referee-run`에 아직 없는 출력 폴더를 지정합니다. 후보의 AST를 검사한 뒤 격리 프로세스에서 개발 폴드를 실행합니다. 시간순 검증에서는 대표 원점 이후의 개발 행에서 정답과 등록 특성 값을 변조한 뒤 후보를 다시 학습해 그 원점의 예측을 대조합니다. 후보가 배치 전체 값에 의존하는지도 검사합니다. 같은 원점의 입력에 제한된 수의 미래 행을 붙여 보고, 그 행의 값도 바꿔 예측을 비교합니다. 행 순서를 바꾼 예측과 새 프로세스에서 저장한 상태를 다시 읽은 예측도 대조합니다. 최대 허용 오차는 `1e-5`입니다. 누수가 적발되면 `DISQUALIFIED_LEAKAGE`로 기록합니다. 이미 만들어진 특성 값의 실제 출처와 공개 시각은 자료를 제공하는 시점에 확인해야 합니다.

`report.json`의 `deployment_recommendation`이 `deploy_ml`이면 누수·재현성 검사, 등록한 성능 기준, 최강 규칙 대비 개선폭을 모두 충족한 것입니다. 단순 규칙이 등록한 성능 기준을 충족하고 ML의 개선폭이 부족하면 `deploy_rule`을 냅니다. 성능 기준이 없는 자동 설계에서는 Search에서 통과한 ML 후보가 없을 때 가장 강한 단순 규칙을 권고할 수 있습니다. 나머지는 `hold_needs_data_or_enrichment`에 해당합니다.

`referee-feedback`은 탐색 폴드의 집계 점수와 오류 진단을 반환합니다. 다중클래스는 각 탐색 폴드의 로그 손실, macro F1, 정확도, 클래스별 정밀도·재현율·건수와 주요 오분류를 보여줍니다. 모델 설계 AI에는 이 출력과 `prompts/autonomous_model_design.md`를 전달합니다. 확인 점수는 심판이 관리하는 `report.json`에서 확인합니다. `referee-run`에 `--candidate-id`, `--parent-id`, `--hypothesis`를 지정하면 실행 폴더의 상위 폴더에 있는 `search_journal.jsonl`에 후보 계보와 탐색 점수가 쌓입니다. 후보 ID를 생략하면 코드 SHA-256을 씁니다.

`referee-evaluate`는 `deploy_ml` 또는 `--approve-rule`을 붙인 `deploy_rule`만 평가합니다. 후보 코드, 실행 레시피, 저장된 모델이나 규칙 상태, 심판 코드와 채점 라이브러리 버전의 해시를 확인합니다. CLI 레시피의 `recipe_sha256`은 제출한 JSON 파일 바이트의 해시입니다. 보류 파일 해시가 일치하면 `HoldoutTicket`이 원장에 공식 채점 시도를 먼저 등록합니다. 같은 보류를 다른 실행 폴더에서 다시 요청해도 같은 평가 담당 원장에서는 차단합니다. 평가 담당자는 원장과 공식 점수를 개발 AI와 별도로 관리합니다. 기본 원장 위치는 `~/.harness/model-lab/referee`이며 `HARNESS_REFEREE_LEDGER`로 지정할 수 있습니다. 공식 집계 결과는 `evaluation.json`과 기존 `holdout.json` 양쪽에 저장합니다.

## 기존 온보딩 레시피의 집계, 외부 기록과 행동 기준

아래는 기존 온보딩 레시피에 넣는 선택 필드입니다. 예시는 장소와 날짜별로 관측한 작업량을 더해 다음 기간의 피크에 대응하는 경우입니다. 원천 정의에서 각 열의 의미·가용 시점을 따로 선언하고, 일반 `features`에는 외부 표의 `forecast`를 등록합니다. 시계열 특성은 프로그램이 자동으로 명세에 등록합니다.

```json
{
  "grain_aggregation": {"group_by": ["site"], "date_column": "day", "aggregations": {"work": "sum"}},
  "asof_joins": [{
    "table_id": "forecast_editions", "left_on": ["site", "day"], "right_on": ["site", "valid_day"],
    "availability_column": "issued_on"
  }],
  "temporal_features": [
    {"column": "last_work", "source": "work", "operation": "lag", "lag": 1, "fill_value": 0},
    {"column": "avg_work", "source": "work", "operation": "rolling_mean", "window": 7, "fill_value": 0},
    {"column": "weekday", "operation": "calendar_dow", "calendar_from": "origin"}
  ],
  "target_transform": {"mode": "threshold_exceeded", "train_quantile": 0.8},
  "feature_groups": {"internal": ["last_work", "avg_work", "weekday"], "external": ["forecast"]},
  "decision_policy": {"threshold": null, "miss_cost": 4, "false_alarm_cost": 1}
}
```

- 집계는 `sum`, `mean`, `count`, `max`를 지원합니다. 전체 단위는 빈 `group_by`로 지정합니다. 하나로 묶이는 원시 행의 결정일·정답 확정일이 달라지면 중단합니다. `count`는 관측값이 있는 행 수입니다. 목표를 구성하는 일부 행의 결과가 비어 있으면 그 집계 목표도 미확정으로 남습니다.
- 외부 표는 키와 유효일을 맞춘 뒤 결정 당시 이용 가능했던 가장 최근 판본 하나를 선택합니다. 미래 판본만 있거나 같은 키·발표 시각에 값이 둘이면 중단합니다. 일중 발표에는 시간대가 있는 ISO 타임스탬프 두 개를 사용합니다. `availability_column`은 발표 시각, `origin_time_column`은 관측 표의 실제 결정 시각입니다. 일 단위 자료로 하루 안의 순서를 검증할 수 없으므로 두 열의 정밀도를 맞춰야 합니다. 시계가 없는 사전 확정표는 `known_in_advance: true`와 값별 사전 확정 근거를 선언합니다.
- 과거 정답은 같은 객체에서 `target_on < origin`인 관측만 씁니다. 과거 입력은 앞선 원점의 가용 시각까지 확인합니다. `lag`와 이동 창은 관측 순서를 따릅니다. 이동 평균·합·최대·모표준편차·0 비율, 같은 요일의 최근 관측 평균, 요일·주말·월·일을 지원합니다. 기록이 없는 날까지 포함할 경우 먼저 관측 달력을 정해야 합니다. 목표일 달력은 결정 시점에 확정된 예정일에만 적용합니다. 보류 정답은 이후 행의 이력에도 들어가지 않습니다.
- `target_transform.threshold`는 실적을 0/1로 바꿀 고정값입니다. `train_quantile`을 쓰면 첫 검증 전에 허용한 초기 학습 마감일까지 확정된 값으로 한 번 계산해 후속 폴드와 보류 구간에 고정합니다. 채점 대상은 기준값을 **초과**한 사건입니다. 별도 필드 `decision_policy.threshold`는 확률을 행동으로 바꾸는 경보 기준입니다. 지정하지 않으면 각 폴드의 학습 점수와 오류 비용으로 정합니다. 최종 추론에는 전체 개발 자료에서 다시 정해 동결한 값을 씁니다. 정책 자체를 생략한 이진 작업의 경보 기준은 0.5입니다.

일중 결정에 일별 발표 자료를 함께 붙이면 발표 시각을 모르는 당일 판본은 제외합니다. 학습기와 포터블 추론기가 같은 경계값에서 같은 경보를 내도록 확률과 경보 임계값은 소수점 12자리에서 비교합니다. Brier 오차에는 원래 확률을 씁니다.

## 기존 LabSpec에서 비교하고 채택하기

`feature_groups`의 각 묶음과 `all_features`는 같은 날짜·후보군·시드·시도 횟수로 각각 학습합니다. `baseline_feature`에 더해 `rule_baselines`에 단순 규칙의 수치 열을 등록할 수 있습니다. 이진 과제의 규칙 열은 [0, 1] 사이 확률입니다. 여러 규칙 중 사용할 규칙은 첫 학습 구간에서 평균 지표와 동률 시 최악 지표로 선택하며, 개발 검증값으로 선택을 바꾸지 않습니다.

| 개발 판정 | 운영에서 쓸 결과 |
| --- | --- |
| `deploy_ml` | 등록한 모델군 수, 평균·최악 성능, 규칙 대비 개선폭과 과제별 포착 기준을 모두 통과한 모델 |
| `deploy_rule` | 규칙이 실용 기준을 만족하고 ML이 규칙 대비 최소 개선폭에 미달하면 동결된 규칙으로 예측 |
| `hold_needs_data_or_enrichment` | 두 채택 조건에 들지 않으면 필요한 원천·공개 시점·행동 단위를 재검토 |

`selection.json`의 `passed`는 ML 엄격 통과를 뜻합니다. 보류 정답은 이 값이 참이고 사전 해시가 일치할 때 채점합니다. `decision_metrics`는 이진 문제에서 정밀도·재현율·F1·헛경보율과 관측당 비용을 제공하고, 순위 문제에서는 정답이 모두 0인 원점 수와 해당 원점에서 소비한 경보 수를 냅니다. 비용 절감률은 (규칙 비용 − 모델 비용) / 규칙 비용입니다. 규칙 비용이 0이면 절감률을 0으로 기록하므로 두 절대 비용을 함께 봅니다. 검증 요약에 나오는 임계값은 폴드 임계값 평균이며 실제 적용값은 `decision_thresholds.folds`, 추론용은 `frozen_model` 또는 `frozen_rule`에 있습니다. [동작하는 레시피와 종합 검증](../tests/local/test_palantir_harness_v3.py)

## 원본 오픈소스와 연결 코드

온보딩의 원천 조인과 검사는 DuckDB·Pandera를 사용합니다. 고정 심판의 후보는 scikit-learn·LightGBM·CatBoost·XGBoost 등을 자유 주방에서 실행하며, 저장한 모델을 다시 불러 예측을 대조합니다. 실행과 평가 기록은 심판·주방·온톨로지 원장에 남깁니다.

## 원본에서 분할 계획까지 단계별로 실행하기

`sources.json`은 원천 테이블 ID를 CSV 경로에 연결한 객체입니다. 상대 경로의 기준은 이 파일의 폴더입니다. `consultation-summary`는 상담에 쓸 원천 구조와 근거를 추립니다. `prepare-data`의 레시피 형식은 `model-lab schema`로 확인합니다.

```powershell
$labPython = '.\.venv\Scripts\python.exe'
& $labPython -m harness model-lab raw-profile --sources sources.json |
    Set-Content -LiteralPath raw-profile.json -Encoding utf8
& $labPython -m harness model-lab consultation-summary --profile raw-profile.json
& $labPython -m harness model-lab prepare-data `
    --sources sources.json --recipe approved-recipe.json --output var/prepared
& $labPython -m harness model-lab build-package `
    --ontology var/prepared/ontology.json --agreement agreement.json --output var/package
& $labPython -m harness model-lab design-splits `
    --provider codex-cli --model <model_id> `
    --design-package var/package/design_package.json --base-config execution-config.json `
    --data var/prepared/development.csv --output var/splits
```

`execution-config.json`에는 `var/prepared/materialization.json`에 기록된 열 이름과 보류 해시 등 실행 계약에 필요한 항목을 넣습니다. `design-splits`에는 보류를 떼어 둔 개발 자료를 넘깁니다. 결과는 `split_plan.json`, `execution_contract.json`, `recipe.json`입니다. 계약과 같은 개발 CSV로 `ontology explore-search`, `model-lab design-run`을 실행합니다. [전체 명령 예시](../README.md#단계별-실행)

새로 확정된 실적에서 모델을 점검하려면 `model-lab monitor-champion`을 사용합니다. 독립 고객 평가에는 `model-lab customer-assess`, 보고서 렌더링에는 `customer-report`를 사용합니다.

## 기존 온보딩 실행 재현

`sources.json`은 로컬 테이블 ID에서 CSV 경로로 가는 JSON 객체입니다. 상대 경로는 `sources.json`의 위치에서 해석합니다. LLM에는 `raw-profile`의 열 목록, 자료형, 결측 여부와 집계 수만 제공합니다. 어떤 열이 정답인지, 언제 사용할 수 있는지와 기준표의 연결 키를 제안하도록 합니다.

```powershell
$labPython = '.\.venv\Scripts\python.exe'
& $labPython -m harness model-lab raw-profile --sources sources.json |
    Set-Content -LiteralPath raw-profile.json -Encoding utf8
& $labPython -m harness model-lab onboard-context --profile raw-profile.json --brief '매주 어떤 상품의 판매량을 확인할지 정한다' |
    Set-Content -LiteralPath onboard-context.json -Encoding utf8
# onboard-context.json을 읽은 LLM의 제안을 proposed-recipe.json에 저장합니다.
& $labPython -m harness model-lab validate-recipe --context onboard-context.json --recipe proposed-recipe.json |
    Set-Content -LiteralPath approved-recipe.json -Encoding utf8
& $labPython -m harness model-lab onboard --sources sources.json --recipe approved-recipe.json `
    --context onboard-context.json --output var/model-lab/prepared
```

`onboard-context`의 `--policy`는 선택 사항입니다. 업무 목표, 평가 기간, 점수 기준처럼 이미 확정한 값을 JSON으로 전달하면 `validate-recipe`가 제안이 해당 값을 보존했는지 확인합니다.

`onboard`는 원본 열의 의미와 사용 가능 시점, 실제 파일 해시, 검증된 다대일 관계를 기존 온톨로지 형식에 저장합니다. 기준일이 있는 관측 CSV, 정적 기준표, 목록으로만 보관할 CSV를 함께 처리합니다. 모델에 쓰지 않는 테이블은 `inventory_only`로 표시합니다. 숫자 열 선택, 합과 차, 곱과 비율을 명세로 지정합니다. 중복 기준표 키, 미래 정답의 입력 유입과 기준일 이후 입력을 검사합니다. `--context`를 전달하면 프로파일을 만든 뒤 원본 파일이 바뀌었는지 확인합니다. 개발, 보류, 추론 파일은 각각 생성합니다. `onboarding.json`의 `holdout_sha256` 값을 고정 심판 레시피에 등록합니다. 온보딩의 `spec.json`과 고정 심판 레시피는 서로 다른 계약이므로 열·시점·폴드·기준을 맞춰 별도로 작성합니다.

## 상담과 설계 검증

고객이 수락한 영수증과 조건을 `validate-design`으로 연결합니다. 원래 제공할 자료, 행동, 결정 시점·단위, 비교 방법, 사용 가능한 외부 테이블을 온톨로지·레시피·브로커 계획에서 대조합니다. 실물 데이터로 검증한 열과 예정된 가공표를 구분합니다. 파일 해시와 과거 조회시각이 검증되지 않은 가공표는 설계 검토에만 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m harness model-lab validate-design --help
.\.venv\Scripts\python.exe -m harness model-lab design-run --help
```

D35 데이터 준비와 역할 도구는 `scripts/d35_data.py`, `scripts/d35_roles.py`에 있습니다. 모델 실행에는 `design-run`의 반복 설계 컨트롤러를 사용합니다.
