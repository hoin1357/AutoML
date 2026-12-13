# AutoML v3.5 서비스 구조

AI는 상담, 온톨로지 연구, 모델 설계의 세 역할을 맡습니다. 모델 설계는 기본적으로 한 연구자가 맡고, 선택하면 현장·통계·머신러닝 관점에서 독립적으로 제안한 뒤 검토합니다. 분할 설계는 독립된 호출로 평가 방식을 제안하고, 프로그램이 계약과 실행 결과를 검사합니다.

## AI 역할과 데이터 흐름

```text
프로그램: 보류 자료 분리·봉인
    ↓ 개발 자료만 프로파일링
상담 LLM: 결정 대상·시점·행동·비용·자료 사용 합의
    ↓ 직전 제안에 대한 명시적 수락 → 프로그램이 합의와 원천 구조 요약 인계
온톨로지 1단계: 열·시점·조인 검증, 공개 API와 승인된 외부 표 연결
    ↓ ServiceOntology / 승인된 입력 / 가공 자료
독립 분할 설계 호출과 프로그램: Search, Hidden Confirmation, Final Holdout 확정
    ↓ ValidatedDesignPackage / ExecutionContract / 심판 레시피
온톨로지 2단계: Search 전용 EDA와 관찰 기록
    ↓
모델 설계 LLM: Search 탐색, Python 코드 제출, 라이브러리 요청
    ↓ 검증된 후보 묶음
프로그램: 고정 심판 + windows_guarded 실행기
    ↓ 개발 집계 피드백
반복 설계 → 선정 후보 확인 평가 → 봉인한 보류 파일 평가 → 고객 보고서
    ↓ 공식 평가 통과 시
입력 양식 → 새 CSV → 검증한 모델 또는 규칙으로 예측
```

| 역할 | 책임 | 주요 코드 |
| --- | --- | --- |
| 상담 LLM | 고객과 결정·행동·자료 사용을 합의하고 모델링 필요성 검토 | `broker/`, `model_lab/design_agreement.py` |
| 온톨로지 LLM | 열의 뜻·관계·공개 시점 확인, 외부 자료 연결, Search 관찰 기록 | `service_ontology/catalog.py`, `linkml_store.py`, `enrichment.py`, `search_eda.py` |
| 모델 설계 LLM | Search 결과로 가설을 세우고 승인된 입력을 쓰는 Python 후보 작성 | `model_lab/components/`, `candidates/`, `src/mlkit/` |
| 프로그램 | 계약 검증, 평가 기준 고정, 보호 실행, 반복 관리 | `model_lab/design_package.py`, `referee.py`, `runtime/`, `orchestration/` |

Python 경로는 `src/harness/` 기준입니다. `harness run-pipeline`은 전 과정을 실행합니다. 모의 고객은 벤치마크에서 실제 고객의 응답을 대신하며 서비스와 별도 모델을 지정할 수 있습니다. `pipeline_summary.json`에 단계와 LLM 사용량을 저장하고 `08_report/`에 고객 보고서를 만듭니다. `model-lab design-run`은 확정된 계약과 개발 자료를 받아 후보 탐색부터 실행합니다. [실행 예시](../README.md#전체-흐름-실행)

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

온톨로지 1단계의 `ontology enrich`는 무료·무인증 공개 API와 고객이 승인한 외부 표를 처리합니다. 제안한 원천의 발행 시각과 조인 키를 검증하고, 결정 당시 공개된 판본만 결합합니다. 자료를 붙일 수 없으면 운영자 요청 목록에 근거와 필요한 조치를 기록합니다. 온라인 공개 자료 접근과 승인된 로컬 표의 명세는 [온톨로지 지침](service-ontology-research.md#공개-데이터-자동-연결)을 참고하세요.

통합 실행에서는 `--approved-local-tables`로 로컬 표 연결을 등록하고 `--approved-source-metadata`로 1차 온톨로지에 원천 식별자와 사용 허가를 전달합니다. 표를 결합할 때 고객의 자료 사용 동의, 온톨로지의 열 명세와 시점 조건을 확인합니다.

분할을 확정한 뒤 온톨로지 2단계의 `ontology explore-search`를 실행합니다. LLM은 격리된 작업공간에서 `list_files`, `read_file`, `run_python`으로 Search 데이터만 확인합니다. 검증된 관찰에는 사용한 파일과 실행 근거를 연결합니다. 모델 설계는 검증한 EDA 결과와 별도의 Search 전용 `search_workspace`에서 이어갑니다. 확인·보류 행과 원천 폴더는 작업공간에서 접근할 수 없습니다.

## 합의에서 실행 계약까지

`_pipeline_intake.py`는 마지막 정식 제안에 대한 수락을 `broker/service.py`의 `finalize_consultation`에 전달합니다. 프로그램이 제안 ID와 수락 발언을 대조해 조건을 그대로 넘기고 상담 영수증에 `source=accepted_offer`를 남깁니다. 수정 요청에는 새 제안을 보여 주고 다시 수락을 받습니다. 인계 후 연구 중에는 고객을 다시 호출하지 않습니다.

`model-lab build-contract`는 세 입력을 받습니다.

| 입력 | 내용 |
| --- | --- |
| `--ontology` | `ServiceOntology` JSON 또는 LinkML YAML |
| `--agreement` | 결정 단위·시점, 허용 자료, 거절한 원천 등을 담은 합의 JSON |
| `--config` | 작업 유형, 정답 열, 분할·확인 구간, 보류 파일 해시, 고객이 합의한 경우의 수치 통과 기준을 담은 실행 설정 JSON |

1. `build_design_package`가 온톨로지와 합의를 대조해 `ValidatedDesignPackage`를 만듭니다. 학습 허용 경로는 `predictive_modeling`과 `reframed_prediction`입니다.
2. 원천과 파생 경로를 따라 승인 입력, 이력 전용 입력, 제외 입력과 정답 열을 나눕니다. 시점을 모르는 자료나 거절한 원천이 우회해서 들어오는지 확인합니다.
3. `build_execution_contract`가 패키지와 실행 설정을 `ExecutionContract`로 연결합니다. 합의된 시점·단위·비용과 승인 입력을 실행 설정으로 덮어쓸 수 없습니다.
4. `execution_contract_to_referee_recipe`가 고정 심판의 레시피를 만듭니다. 계약에는 온톨로지·합의·패키지의 해시를 보관합니다.

출력은 `design_package.json`, `execution_contract.json`, `recipe.json`입니다. 기존 출력은 덮어쓰지 않습니다. 자동 연결은 합의를 실행 규칙으로 옮기는 작업입니다. 평가 구간이나 보류 파일 해시를 임의로 만들어 주지는 않습니다.

지원 작업은 회귀(`regression`), 이진 분류(`binary`), 다중클래스 분류(`multiclass`), 순위(`ranking`)입니다. 입력 구조와 작은 예시는 [설계 패키지 테스트](../tests/local/test_design_package.py)에 있습니다.

## 전용 ML 라이브러리와 Python 후보

공개 패키지는 `src/mlkit/`에 있으며 `harness`와 같은 휠에 포함됩니다. 개발 환경에서는 `pip install -e '.[model-lab]'`로 설치합니다. 후보 코드는 `from mlkit import ...`로 구성요소를 가져올 수 있습니다. 구현은 `src/harness/model_lab/components/`에 있습니다. 구성요소는 scikit-learn 등 `model-lab` 선택 의존성을 사용합니다.

| 모듈 | 기능 |
| --- | --- |
| `features.py` | 달력과 과거 이력 특징 |
| `preprocessing.py` | 수치·범주·표 형태 전처리 |
| `targets.py`, `objectives.py` | 정답 변환, 목적함수·조합 검증 |
| `estimators.py`, `tuning.py` | 표준 추정기, 내부 분할·튜닝 |
| `postprocessing.py`, `pipeline.py` | 후처리와 전체 파이프라인 |
| `registry.py`, `contracts.py` | 구성요소 조회·소스 검사와 상태 계약 |

설계 LLM은 `inspect_component`와 `inspect_candidate`로 구현과 저장된 후보를 읽습니다. `screen_candidate`와 `submit_candidate`는 `experiment`로 단일 후보나 여러 실험을 받고, `source_code`로 `fit`과 `predict`를 구현한 Python 후보도 받습니다. 프로그램은 각 후보를 같은 평가 단계에서 차례로 검사합니다. 전체 Search를 통과한 후보만 확인 평가 대상이 됩니다.

후보는 `candidates/`의 계약·소스 검증과 고정 심판을 거칩니다. 실행기에는 공개 구성요소가 있는 최소 `mlkit`를 복사합니다. 후보의 import와 평가 자료 접근은 실행 계약과 작업공간으로 제한합니다. 기존 `compose`, `patch`, `custom` 데이터의 처리는 후보 계약 호환용으로 유지합니다.

Optuna, StatsForecast, SHAP, MAPIE, category_encoders는 `model-lab` 선택 의존성으로 설치할 수 있습니다.

### `request_library`

LLM은 패키지명, import 이름, 필요한 이유와 기대 효과를 요청합니다. 컨트롤러는 이름과 위험한 모듈 여부를 검사합니다. 이미 설치된 모듈은 검사 후 추가 허용 목록에 넣습니다.

새 설치는 기본 허용입니다(`DesignBudget.allow_library_install=True`). `DesignBudget.approved_installable_packages`에 등록된 배포판만 호스트 Python 환경에 설치할 수 있습니다. `--no-allow-library-install`로 새 설치를 끌 수 있습니다. 설치 거절·실패 이유는 다음 설계 턴에 전달합니다.

## 반복 컨트롤러

`orchestration/`의 `IterativeDesignController`는 문맥 구성, 설계 요청, 후보 검증, Search 평가와 피드백을 반복합니다. 모델 설계 AI가 남은 시간과 토큰을 보고 종료를 판단하며, 프로그램은 작업 시작 전에 시간과 호출 예산을 확인합니다. 기본 한도는 24시간과 입력·출력 합계 100만 토큰입니다. 연속 실패 8회에서 중단하며 라이브러리 요청 한도는 10회입니다.

`orchestration/context.py`는 전송 직전에 고객의 결정·평가 기준, 승인 입력과 제한, 관찰 근거를 묶습니다. 빠른 평가와 전체 Search 각각에서 선두와 최근 두 후보를 요약합니다. 이전 후보는 `earlier_bundle_ids`에서 찾아 상세 조회합니다. 연구자가 `research_note`에 남긴 가설과 다음 계획은 다음 요청에도 전달합니다. 원본 행과 보류 결과는 전달하지 않습니다.

`budget_signal`은 남은 예산과 턴당 평균 비용으로 다음 실험의 여유를 알려 줍니다. 연구자가 종료를 판단하고, 프로그램은 고정 레시피로 후보 통과 여부를 다시 계산합니다. [실험·연구 노트·사용량](model-lab.md)

고객이 합의한 수치 기준은 `gate`와 `secondary_gates`로 적용합니다. 기본적으로 누수·재현성 검사와 최강 규칙 대비 양의 개선폭을 요구합니다. 탐색에서 선택한 ML 후보 한 개를 확인 구간에서 평가합니다. 통과하면 후보를 고정하고 `ready_for_holdout.json`을 남깁니다. Search에서 적합한 ML을 찾지 못하면 규칙의 적용 기준을 확인해 `deploy_rule`을 권고할 수 있습니다. 필요한 자료가 부족하면 `needs_enrichment`를 반환합니다.

상태와 실행 기록은 출력 폴더에 저장합니다. `--resume`은 입력·계약의 일치를 검사합니다. 중단된 평가 예약을 무조건 다시 실행하지 않으므로 재개가 같은 평가의 중복 실행을 뜻하지 않습니다.

실행기의 보호 범위는 [Windows 실행 문서](windows-runtime.md)를 참고하세요.
