# 4세대 하네스 구조

고객의 결정을 정의하는 일, 데이터의 뜻을 정리하는 일, 모델을 설계하는 일, 결과를 판단하는 일을 나눕니다. LLM은 제안하고 프로그램은 계약과 실행 결과를 검사합니다.

## 네 축과 데이터 흐름

```text
상담 LLM: 결정 대상·시점·행동·비용·자료 사용 합의
    ↓ 고객 합의 + 원천 프로파일
LinkML 온톨로지 LLM: 조작 도구 + DuckDB 조인 검증
    ↓ ServiceOntology JSON / LinkML YAML
ValidatedDesignPackage + 실행 설정
    ↓ 자동 변환
ExecutionContract + 심판 recipe.json
    ↓
모델 설계 LLM: compose / patch / custom / request_library
    ↓ 검증된 후보 묶음
프로그램: 고정 심판 + windows_guarded 실행기
    ↓ 개발 집계 피드백
반복 설계 → 선택한 후보 확인 평가 → 보류 평가 준비
```

| 축 | 책임 | 주요 코드 |
| --- | --- | --- |
| 상담 LLM | 고객과 결정·행동·자료 사용을 합의하고 모델링 필요성 검토 | `broker/`, `model_lab/design_agreement.py` |
| 온톨로지 LLM | 열의 뜻·관계·원천·사용 가능 시점·빠진 자료 구조화 | `service_ontology/catalog.py`, `linkml_store.py`, `llm_tools.py` |
| 모델 설계 LLM | 승인된 입력으로 후보 조립·수정·직접 작성 | `model_lab/components/`, `candidates/` |
| 프로그램 | 계약 검증, 평가 기준 고정, 보호 실행, 반복 관리 | `model_lab/design_package.py`, `referee.py`, `runtime/`, `orchestration/` |

Python 경로는 `src/harness/` 기준입니다. 이 흐름은 도구와 명령의 연결 구조입니다. `design-run` 하나가 상담이나 온톨로지 작성을 처음부터 모두 수행하는 것은 아닙니다.

## LinkML 온톨로지와 LLM 조작 도구

`ServiceOntology`는 원천 목록, 엔터티, 속성, 관계, 외부 자료, 부족한 자료와 행동을 담습니다. `linkml_store.py`가 LinkML YAML로 내보내고 복원합니다. LinkML 스키마와 복원된 서비스 온톨로지 양쪽을 검증합니다.

LLM은 `OntologyToolkit`의 도구 스키마와 `dispatch`로 초안을 조작합니다.

- `inspect_sources`: 원천과 열 정보 확인.
- `add_or_update_entity`, `set_property`, `exclude_input`: 대상·속성·제외 입력 설정.
- `add_relationship`, `attach_external_reference`: 자료 관계와 외부 원천 등록.
- `add_gap`, `add_action`: 부족한 자료와 결정할 행동 기록.
- `test_join_asof`: DuckDB로 로컬 CSV 연결 시험.
- `validate_and_build`: 검증한 온톨로지와 LinkML YAML 생성.

`test_join_asof`는 행 원문 대신 연결률, 중복 키와 미래 자료 위험 등 집계를 반환합니다. 시점 조인은 각 결정 시점 이하의 가장 최근 공개 자료를 선택합니다. 미래 자료 위험 수치는 시점 필터 없는 동일 키 연결에서 계산하므로, 안전한 과거 버전이 있어도 0보다 클 수 있습니다. DuckDB 확장 자동 설치·로드는 끄고, 로컬 CSV를 읽은 뒤 외부 접근을 막습니다.

`ontology enrich`는 공개 자료 보강과 현장에 요청할 자료 목록을 담당합니다. 외부 원천 등록만으로 연결 검증이나 모델 입력 승인이 끝나지는 않습니다.

## 합의에서 실행 계약까지

`model-lab build-contract`는 세 입력을 받습니다.

| 입력 | 내용 |
| --- | --- |
| `--ontology` | `ServiceOntology` JSON 또는 LinkML YAML |
| `--agreement` | 결정 단위·시점, 허용 자료, 거절한 원천 등을 담은 합의 JSON |
| `--config` | 작업 유형, 정답 열, 분할·확인 구간, 보류 파일 해시, 통과 기준 등 실행 설정 JSON |

1. `build_design_package`가 온톨로지와 합의를 대조해 `ValidatedDesignPackage`를 만듭니다. 학습 허용 경로는 `predictive_modeling`과 `reframed_prediction`입니다.
2. 원천과 파생 경로를 따라 승인 입력, 이력 전용 입력, 제외 입력과 정답 열을 나눕니다. 시점을 모르는 자료나 거절한 원천이 우회해서 들어오는지 확인합니다.
3. `build_execution_contract`가 패키지와 실행 설정을 `ExecutionContract`로 연결합니다. 합의된 시점·단위·비용과 승인 입력을 실행 설정으로 덮어쓸 수 없습니다.
4. `execution_contract_to_referee_recipe`가 고정 심판의 레시피를 만듭니다. 계약에는 온톨로지·합의·패키지의 해시를 보관합니다.

출력은 `design_package.json`, `execution_contract.json`, `recipe.json`입니다. 기존 출력은 덮어쓰지 않습니다. 자동 연결은 합의를 실행 규칙으로 옮기는 작업입니다. 평가 구간이나 보류 파일 해시를 임의로 만들어 주지는 않습니다.

지원 작업은 회귀(`regression`), 이진 분류(`binary`), 다중클래스 분류(`multiclass`), 순위(`ranking`)입니다. 입력 구조와 작은 예시는 [설계 패키지 테스트](../tests/local/test_design_package.py)에 있습니다.

## 전용 ML 라이브러리와 세 가지 설계

`src/harness/model_lab/components/`는 모델 설계에 쓰는 전용 Python 라이브러리입니다. 내부 구현은 scikit-learn 등 설치된 ML 라이브러리를 사용합니다.

| 모듈 | 기능 |
| --- | --- |
| `features.py` | 달력과 과거 이력 특징 |
| `preprocessing.py` | 수치·범주·표 형태 전처리 |
| `targets.py`, `objectives.py` | 정답 변환, 목적함수·조합 검증 |
| `estimators.py`, `tuning.py` | 표준 추정기, 내부 분할·튜닝 |
| `postprocessing.py`, `pipeline.py` | 후처리와 전체 파이프라인 |
| `registry.py`, `contracts.py` | 구성요소 조회·소스 검사와 상태 계약 |

설계 LLM은 `inspect_component`로 구현을 확인하고 세 방식으로 후보를 제출합니다.

- **compose:** 구성요소를 import하여 파이프라인을 조립합니다.
- **patch:** 구성요소 소스를 참고하거나 복사해 정해진 함수 슬롯을 수정합니다. 부모 후보 ID·소스 해시와 수정본을 함께 제출합니다. 전체 알고리즘을 바꿔야 하면 `custom`을 사용합니다.
- **custom:** `fit(train_df, target_col, context)`와 `predict(eval_df, model_state, context)`를 자유 코드로 작성합니다.

모든 방식은 `candidates/`의 계약·소스 검증과 같은 심판을 거칩니다. 자유 코드도 승인되지 않은 import나 평가 자료 접근을 허용하지 않습니다. 실행기에는 허용 구성요소만 `mlkit`로 노출하며, 호스트의 레지스트리와 심판은 넣지 않습니다.

Optuna, StatsForecast, SHAP, MAPIE, category_encoders는 `model-lab` 선택 의존성으로 설치됩니다. 설치됐다는 사실이 모든 후보에서 자동 사용된다는 뜻은 아닙니다.

### `request_library`

LLM은 패키지명, import 이름, 필요한 이유와 기대 효과를 요청합니다. 컨트롤러는 이름과 위험한 모듈 여부를 검사합니다. 이미 설치된 모듈은 검사 후 추가 허용 목록에 넣습니다.

새 설치는 기본으로 꺼져 있습니다. CLI의 `--allow-library-install`과 `DesignBudget.approved_installable_packages` 조건을 모두 만족해야 합니다. 기본 승인 목록은 `torch`, `imbalanced-learn`, `skrub`, `prophet`, `tabpfn`, `neuralforecast`, `mlforecast`입니다. 설치는 호스트 Python 환경에서 수행하며, 거절·실패 이유는 다음 설계 턴에 전달합니다. CI와 스모크는 실제 추가 설치를 요구하지 않습니다.

## 반복 컨트롤러

`orchestration/`의 `IterativeDesignController`는 문맥 구성, 설계 요청, 후보 조립, 개발 평가와 피드백을 반복합니다. 기본 예산은 8턴, 후보 5개, 구성요소 조회 3회, 라이브러리 요청 2회, 1,800초입니다. 전체 시간은 새 작업의 시작 한도이며, 이미 진행 중인 동기 호출을 그 시각에 강제 종료하는 한도는 아닙니다.

문맥은 허용 필드로 구성하며 원본 행과 보류 결과를 다음 제안에 넘기지 않습니다. 프로그램은 고정 레시피로 통과 여부를 다시 계산합니다. LLM의 ‘통과했다’는 주장을 채택 근거로 쓰지 않습니다.

탐색에서 선택한 후보 한 개를 확인 구간에서 평가합니다. 조건을 통과하면 후보를 고정하고 `ready_for_holdout.json`을 남깁니다. 보류 채점은 별도 단계입니다. 자료가 부족하면 `needs_enrichment`로 보강 필요를 반환할 수 있습니다.

상태와 실행 기록은 출력 폴더에 저장합니다. `--resume`은 입력·계약의 일치를 검사합니다. 중단된 평가 예약을 무조건 다시 실행하지 않으므로 재개가 같은 평가의 중복 실행을 뜻하지 않습니다.

실행기의 보호 범위는 [Windows 실행 문서](windows-runtime.md)를 참고하세요.
