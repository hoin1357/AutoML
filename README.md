# AutoML Studio 4.0 베타

**[Windows 10·11 x64 설치 파일 다운로드 (베타 5)](https://github.com/hoin1357/AutoML/releases/download/v4.0.0-beta.5/AutoML-Studio-4.0.0-beta.5-windows-x64-setup.exe)** · [릴리스 정보와 SHA-256](https://github.com/hoin1357/AutoML/releases/tag/v4.0.0-beta.5)

설치 후 시작 메뉴에서 **AutoML Studio 4**를 여세요. Python과 학습 라이브러리가 포함돼 있습니다. Microsoft Edge WebView2 런타임이 필요합니다. 창을 닫으면 트레이에서 계속 실행됩니다. 끝내려면 트레이 아이콘을 우클릭해 종료하세요. 학습을 중단하려면 작업실에서 먼저 중단 버튼을 누르세요. 프로젝트는 사용자 홈의 `.harness/studio/projects`에 저장됩니다.

### 파일이나 폴더를 선택한 뒤

- **모든 새 프로젝트**가 기존 v3.5 AI 상담, 온톨로지 연구, 모델 설계와 비교, 독립 평가, 보고서 흐름을 사용합니다. 연결 화면에서 설치된 Codex CLI 또는 입력한 OpenAI API 키로 조회한 모델을 선택합니다. Codex 기본값은 로컬 설정과 활성 프로필을 반영합니다. 실제 응답 형식 지원 여부는 상담에서 확인됩니다.
- **파일이나 폴더를 첨부**하면 지원하는 표를 이 PC에 각각 저장하고 읽기 진행률을 표시합니다. 병합본과 원본, 테스트 파일을 미리 구분할 필요가 없습니다. 목표를 비워 두면 ‘상담시작’으로 진행합니다.
- **전송에 동의한 뒤** 온톨로지 AI가 요청과 표별 열 이름, 날짜·고유 번호 후보, 파일명에서 추출한 용도 표시를 짧게 검토합니다. 첫 검토 범위는 앞쪽 48개 표와 표마다 최대 48개 열입니다. 상담과 사전 검토에는 낮은 추론 수준을 적용하고 본 연구에서는 원래 설정을 사용합니다.
- **자료 분류와 검증 방법**은 AI가 정합니다. 필요한 경우 상담에서 업무 목표를 확인합니다. 같은 단위와 열을 가진 표는 행을 이어 붙이고 고유한 기준으로 연결되는 보조 자료는 열을 붙입니다. 연결 검사가 실패하면 AI가 한 번 재검토합니다. 중복 자료나 서로 다른 목적의 자료는 따로 보관하고 실제 분석에 쓰는 표는 채팅에서 확인할 수 있습니다.
- **데스크톱에서 첨부**할 때는 끌어놓기와 첨부 버튼 모두 CSV, XLSX, TSV, Parquet, JSON, JSONL, CSV.GZ를 지원합니다. 분석용 ZIP은 지원하는 표를 모두 읽습니다. 암호가 걸린 파일과 ZIP 안의 ZIP은 제외됩니다.
- **큰 Parquet 확인만**은 지정한 로컬 문자열 Parquet의 크기·형식과 파일에 기록된 행·열만 확인합니다. 이 선택으로 상담·학습·최종평가는 시작하지 않으며, 기존에 쓰던 Parquet나 ZIP을 처리하려면 일반 **파일 첨부**를 사용하세요.
- **새 데이터로 예측**은 사용이 승인된 프로젝트의 결과 화면에서 입력 양식을 확인한 뒤 파일이나 폴더를 끌어 놓거나 선택하세요. 70MB가 넘는 자료도 나눠 읽고 원래 행 순서대로 결과 CSV 하나를 만듭니다. 순위 모델에서는 같은 그룹을 함께 처리할 메모리가 필요합니다. 베타 3에서 만든 기존 모델도 그대로 예측할 수 있습니다.
- 텍스트는 UTF-8로 저장하세요. JSON은 객체 배열, JSONL은 한 줄에 객체 하나로 만드세요. JSON과 Parquet의 중첩 데이터는 먼저 일반 열로 펼쳐 주세요. XLSX는 데이터가 있는 첫 시트만 읽으며 수식은 값으로 바꿔 주세요. 압축 해제와 변환에 쓸 임시 디스크 공간이 필요합니다.
- 상담에서 예측 목표와 실제 업무 시점에 쓸 수 있는 정보를 확인합니다. 예를 들어 다음 날 매출을 예측한다면 날짜순으로 평가하고 당일 실제 방문객 수는 입력에서 제외합니다.
- 파일 합계나 변환 결과가 70MB를 넘거나 50만 행을 넘으면 디스크에 Parquet로 저장합니다. 더 작은 자료도 여유 메모리에 따라 같은 방식으로 처리합니다. 최종 평가 자료를 먼저 분리하고 개발 자료만 나눠 읽어 상담용 통계를 계산합니다.
- 프로그램이 CPU 사용량과 한 번에 읽는 행 수를 조절합니다. 빠른 후보 비교에서는 일부 일반 회귀·분류 문제의 훈련 행만 표본으로 줄일 수 있습니다. 시간순·그룹별 검증과 정식 실험, 독립 평가는 기존 분할을 유지합니다. 모델 학습과 평가에는 여전히 데이터와 모델에 맞는 메모리가 필요합니다.

### 소스에서 Windows 설치 파일 빌드

PowerShell 7, Rust MSVC, Visual Studio 2022 C++ 빌드 도구 및 Windows SDK, Node.js와 npm, uv, NSIS 3.13이 필요합니다. `makensis.exe`를 PATH에 넣고 저장소 루트에서 `pwsh -File scripts/build_desktop.ps1`을 실행하세요. 빌드 폴더는 `%LOCALAPPDATA%\AutoMLBuild`입니다. Python 실행 환경은 설치 목록과 조립 스크립트의 해시가 같은 경우에만 재사용합니다. 중단된 빌드는 비어 있는 `-BuildRoot`로 다시 시작하세요. 설치 파일 구성이 바뀌었거나 기존 설치본에 구성 기록이 없을 때는 이전 프로그램을 제거한 뒤 설치하거나 빈 폴더를 선택하세요. 사용자 프로젝트는 설치 폴더 바깥에 보관됩니다.

## v3.5 연구 엔진

**일상적인 말로 고민을 설명하고 표 데이터를 맡기면, AI가 첫 상담에서 문제를 함께 정하고 스스로 연구합니다.** 다음 날 업무에 쓸 수 있게 한국어 보고서와 검증된 예측 방법을 제공하는 것이 목표입니다. 업종에 관계없이 CSV로 다룰 수 있는 예측 문제부터 지원합니다.

- [서비스 비전과 작업 인계](docs/SERVICE_VISION_AND_HANDOFF.md) · 목표, v3.5 구조, 사람 개발자와의 비교, 다음 실험
- [벤치마크 자료와 실행법](benchmarks/README.md) · 입력 CSV, 실행 설정, 고객 카드, 실제 결과 예시
- [설치와 빠른 확인](#windows-설치와-빠른-확인) · Python 환경과 검증 명령

작업 흐름 버전은 **v3.5**입니다. Python 패키지 `shopping-research-harness`와 `prompts/manifest.json`의 릴리스 버전은 각각 **3.0.0**입니다.

## 소스에서 브라우저로 시작하기

1. Windows 64비트에서 GitHub의 **Code → Download ZIP**을 선택하세요. 쓰기 가능한 폴더에 모두 풀고 [AutoML.cmd](AutoML.cmd)를 더블클릭하세요. 처음에는 Python 3.11과 필요한 패키지를 준비합니다. Python이 없다면 설치 안내를 따르세요. 브라우저가 열릴 때까지 기다리세요. Node.js는 필요 없습니다.
2. **AI 연결**에서 본인의 OpenAI API 키를 입력하고 조회된 모델을 선택하세요. 모델 조회 권한과 실제 답변 생성 가능 여부는 다릅니다. 기본은 이번 실행에만 키를 사용합니다. 저장을 선택하면 Windows 자격 증명 관리자에 보관합니다. 이미 로그인된 Codex CLI도 선택할 수 있습니다.
3. **예시 자료로 시작**을 누르거나 CSV·XLSX 파일 또는 폴더를 첨부하고 “예약 취소가 많은데 내일 누구에게 먼저 전화해야 할까요?”처럼 적으세요. 예시는 [Ames Housing](benchmarks/README.md)의 다섯 가지 속성과 식별자, 달러로 환산한 거래가를 사용합니다. 엑셀은 첫 데이터 시트만 읽습니다. 수식은 값으로 바꿔 주세요.
   - **폴더 첨부** 또는 끌어놓기로 하위 폴더까지 함께 읽습니다. 다른 폴더도 **폴더 추가**로 불러올 수 있습니다. 선택한 파일 합계와 결합한 CSV는 각각 70MB까지입니다. 병합본과 원본의 역할은 AI가 구분합니다.
   - 열 이름이 같으면 행을 이어 붙입니다. 서로 다른 표는 기준 파일과 공통 열이 하나이고 보조 표의 해당 값이 고유해야 합니다. 예를 들어 매출을 기준으로 매장 정보를 붙이려면 두 표에 매장 번호를 넣고 모든 매장이 매장 정보에 한 번씩 나오게 준비하세요.
4. **빠른 연구**를 누르면 작업 시간을 고를 수 있습니다. 빠른 연구는 30분, 표준 연구는 3시간, 심층 연구는 24시간입니다. 토큰 한도는 기본으로 비어 있습니다. 화살표를 눌러 분석할 자료와 전송 범위를 확인하세요. 상담을 시작하면 AI가 검증 방법을 정하고 프로그램이 최종 평가 자료를 분리합니다.
5. **상담 시작** 후 AI와 목적, 사용할 자료, 기존 방식과 실수 비용을 정하세요. 제안에 답변해 조건을 바꾸거나 **계획 수락**을 누르세요. 수락 후 기존 하네스가 데이터 조사, 모델 설계, 검증, 한국어 보고서 생성을 자동으로 진행합니다. 한 번에 한 의뢰만 진행합니다. 탭을 닫아도 작업은 계속됩니다. PC와 실행 창은 켜 두세요.
6. **최근 프로젝트**에서 상담을 다시 열거나 **결과 및 보고서**에서 PDF 또는 HTML을 내려받으세요. 첫 장에는 예측 성능과 비교 결과, 둘째 장에는 사용 예시와 주의사항이 나옵니다. PDF는 처음 받을 때 이 PC의 Chrome 또는 Edge로 만듭니다. 검증을 통과하면 입력 양식을 받아 **새 데이터로 예측**하세요. 기존 환경의 승인 기록과 실행 파일을 사용하며 추가 학습과 API 호출 없이 결과 CSV가 저장됩니다.

**자동 보고서** · 프로그램이 검증 수치, 그래프, 사용 조건을 확정합니다. 최종 평가를 통과하고 예산이 남으면 연결된 AI에 업무 요약과 집계 결과만 보내 해석과 활용 예시를 한 번 요청합니다. 이 호출도 연구 예산에 포함합니다. 응답이 없거나 형식 검사를 통과하지 못해도 프로그램이 보고서를 완성합니다. 적용 보류 시에는 확인할 내용과 다음 단계를 안내합니다. 저장한 보고서를 다시 열거나 내려받을 때는 AI를 호출하지 않습니다.

**연구 예산** · Studio의 새 프로젝트에서는 토큰 상한 없이 남은 시간과 실험 결과를 보고 추가 실험과 최종 검증을 조절합니다. 상담부터 복구 요청까지 사용량을 합산하고, 고객의 답변 대기 시간은 제외합니다. API 요금은 실제 사용량에 따라 늘어날 수 있습니다. 토큰 한도를 직접 정하면 다음 요청을 보낼 여유가 없을 때 추가 AI 호출을 멈춥니다. 마지막 요청과 진행 중인 학습·검증은 한도를 넘길 수 있습니다. 시간이 부족하거나 검증을 통과한 후보가 없으면 적용을 보류합니다.

**오류 복구** · 연구 중에 잘못 연결한 열, 분석 도구 오류, 모델 학습 실패가 발견되면 담당 AI에 오류 유형과 수정 단서를 전달합니다. 복구 시도 횟수는 연구 현황에 표시합니다. 고객 합의와 평가 기준을 유지하며, 무결성 문제나 독립 평가 오류는 AI가 임의로 고치거나 다시 채점할 수 없습니다.

브라우저는 이 PC의 로컬 서버에 연결됩니다. 상담 내용·자료 요약·실험 결과는 선택한 AI 제공자에게 전달됩니다. 외부 자료 검색과 연구 중 라이브러리 추가 설치는 꺼져 있습니다. 생성된 코드는 이 PC에서 실행되며 [Windows 보호 실행기](docs/windows-runtime.md)는 완전한 격리를 제공하지 않습니다. 개인정보나 기밀을 제거하고 사용하세요. 실행 창의 접속 주소와 자료·상담 이력이 포함된 프로젝트 폴더는 공유하지 마세요. 기본 저장 위치는 `%USERPROFILE%\.harness\studio\projects`입니다.

## 세 가지 AI 역할과 실행 프로그램

**상담 LLM → LinkML 온톨로지 LLM → 모델 설계 LLM → 프로그램(심판·실행기)**

| 역할 | 맡는 일 |
| --- | --- |
| 상담 LLM | 고객과 결정 대상·시점·행동·실수 비용·자료 사용 범위를 합의합니다. |
| LinkML 온톨로지 LLM | 1차에서 데이터의 뜻·관계·시점을 기록하고 무료·무인증 공개 API와 승인된 외부 표를 검증합니다. 2차에서 Search 구간을 직접 분석합니다. |
| 모델 설계 LLM | 현장 가설과 반례를 검토하고 파생 변수, 교차 검증, 오류 분석과 다음 실험을 결정합니다. `experiment`, `mlkit`, 직접 작성한 Python으로 후보를 만듭니다. |
| 프로그램 | 합의를 실행 계약으로 바꾸고 고정된 심판이 후보를 평가합니다. 기본 Windows 실행기가 별도 프로세스에서 후보를 실행합니다. |

분할 설계는 연구 전에 평가 조건을 고정하는 독립 호출입니다. 프로그램은 승인된 입력, 개발·확인·보류 구간, 통과 기준을 검사합니다. [전체 구조와 코드 위치](docs/architecture.md)

Studio의 **상담 전 확인 → 연구 방식**에서 모델을 실험할 순서를 정합니다. **단계별 연구**는 한 AI가 기본 방법을 시험하고 약점을 개선하는 기본 방식입니다. **세 관점 비교**는 같은 AI가 현장·통계·머신러닝 관점별로 독립적인 제안을 낸 뒤 함께 검토합니다. 초반 여유가 부족하면 단계별 연구로 전환합니다. 두 방식 모두 조건이 맞으면 프로그램이 모델 결합과 예측값 보정을 추가로 비교합니다. **기존 자율 연구**는 한 AI가 순서를 직접 정하고 프로그램의 자동 추가 비교는 생략합니다. 최종 평가 기준은 같습니다. CLI에서는 `run-pipeline`과 `model-lab design-run`에 `--research-mode guided`, `team`, `legacy` 중 하나를 지정합니다. [선택 기준과 제약](docs/model-lab.md#연구-방식과-후보-비교)

## Windows 설치와 빠른 확인

64비트 Windows와 **CPython 3.11**을 권장합니다. PowerShell에서 저장소 루트로 이동해 실행합니다. 기본 실행에는 WSL이 필요하지 않습니다.

```powershell
.\scripts\setup.ps1
.\scripts\smoke.ps1
```

`setup.ps1`은 `.venv`를 만들고 전체 선택 의존성을 설치합니다. 이미 가상환경이 있다면 해당 환경을 활성화한 뒤 직접 설치할 수도 있습니다.

```powershell
python -m pip install -e ".[dev,api,model-lab,research,studio]"
python -c "from mlkit import ModularPipeline; import mlkit; print(mlkit.__file__)"
python -m harness doctor
python -m harness prompts validate
```

편집 가능 설치에서는 `mlkit.__file__`이 `src/mlkit/__init__.py`를 가리킵니다. `model-lab` 선택 의존성에는 scikit-learn, LightGBM, CatBoost, XGBoost, statsmodels와 Optuna, StatsForecast, SHAP, MAPIE, category_encoders가 들어 있습니다.

기존 터미널 메뉴는 `python scripts/start_automl.py`로 실행합니다. 환경변수 또는 로컬 `.env.local`에 `AUTOML_PROVIDER`(`openai` 또는 `codex-cli`)와 `AUTOML_MODEL`을 지정하세요. 터미널에서 정해진 설정을 쓰려면 `AUTOML_CONFIG`에 [설정 예시](benchmarks/configs/)와 같은 JSON 경로를 지정하세요. 브라우저는 화면에서 선택한 분할 조건을 사용합니다.

웹 소스는 `web/`에 있습니다. 화면 코드를 수정했다면 해당 디렉터리에서 `npm ci`와 `npm run build`를 실행하고 생성된 `public/app.js`도 함께 반영하세요. 로컬 서버는 `python -m harness.studio`로 시작할 수 있습니다.

아래 예시는 저장소 `.venv`의 Python을 사용합니다.

```powershell
$labPython = '.\.venv\Scripts\python.exe'
$serviceModel = 'gpt-6.2-sol' # 연결한 계정에서 사용할 수 있는 모델로 지정
& $labPython -m harness ontology --help
& $labPython -m harness model-lab --help
```

## 핵심 CLI

### 전체 흐름 실행

실제 LLM을 사용하는 공식 최종평가는 **Studio**에서 진행합니다. 아래 CLI 명령은 상담·모델 개발의 흐름을 점검하지만 공식 성적을 만들지 않습니다.

직접 상담은 `--interactive`로 시작합니다. 결과 폴더의 `pipeline_summary.json`에서 단계별 진행 상황과 LLM 사용량을 확인합니다. [실험과 사용량 해석](docs/model-lab.md)

```powershell
& $labPython -m harness run-pipeline --interactive --data decisions.csv `
    --config pipeline-config.json --output-dir var/my-run `
    --provider codex-cli --model $serviceModel --no-public-data --skip-holdout

# 이미 Studio의 공식 평가를 통과한 실행의 입력 양식으로 새 파일에 적용
& $labPython -m harness predict --run-dir var/previous-studio-run --data next.csv --output predictions.csv
```

예측 결과는 입력 순서대로 기록합니다. `row_number`는 원본 행 순서, `row_id`는 설정한 식별자입니다. `prediction`은 회귀 예측값, 이진 분류의 양성 확률, 다중 분류의 선택된 범주 또는 순위 점수입니다. 이진 분류와 순위 문제의 `priority`는 검토 순서이고 `action=1`은 합의한 기준에 따라 선별된 대상입니다. 시간순 이력에는 기존 개발 자료에서 확정·공개된 기록만 사용합니다.

### 검증용 모의 상담

모의 고객 카드 JSON과 서비스 원천을 준비한 뒤 아래처럼 실행합니다. `--config`에는 알고 있는 작업 유형, 정답 열, 시점 열, 입력 열을 지정합니다. 이 예시는 서비스 역할에 `gpt-6.2-sol`과 `ultra`, 모의 고객에 `gpt-6.1-terra`와 `max`를 지정합니다. 연결한 계정에서 각 모델과 추론 수준을 사용할 수 있어야 합니다.

```powershell
& $labPython -m harness run-pipeline `
    --data decisions.csv --customer-card customer-card.json `
    --config pipeline-config.json --output-dir var/pipeline-run `
    --provider codex-cli --model gpt-6.2-sol --reasoning-effort ultra `
    --customer-provider codex-cli --customer-model gpt-6.1-terra --customer-reasoning-effort max --no-public-data --skip-holdout
```

기존 합의로 시작하려면 원래 상담 영수증과 대화가 포함된 `--agreement agreement.json`을 전달하고 `--customer-*` 옵션을 뺍니다. 여러 원천은 `--sources`에 표 ID와 CSV 경로를 매핑한 JSON으로 전달하고 모델링 기준 표를 `--primary-table`로 지정합니다.

보류 자료를 먼저 분리한 뒤 개발 원천 프로파일, 고객 합의, 1차 온톨로지, 분할 설계, Search EDA, 모델 설계와 확인 평가를 연결합니다. 별도로 봉인한 보류 자료는 `--holdout`과 해당 분할 정보를 사용합니다. 새 폴더나 빈 폴더를 `--output-dir`에 지정합니다. 고객 보고서는 Markdown·HTML·JSON으로 저장하고 `--pdf`로 PDF를 추가할 수 있습니다. `--skip-holdout`은 공식 채점을 생략하므로 새 파일 예측을 승인하지 않습니다.

Windows 메뉴와 벤치마크에서 쓰는 `--no-public-data`는 공개 자료 조회와 추가 라이브러리 설치를 끕니다. 선택한 LLM 제공자에게는 상담 내용과 자료 요약, 실험 결과 등이 전달될 수 있습니다. 전송이 허용된 자료만 사용하세요. 통합 실행의 `--offline`은 원격 LLM까지 거부하므로 Python에서 모의 응답을 주입하는 로컬 검증용입니다.

고객에게는 그림과 성능 비교가 담긴 HTML이나 PDF를 전달하세요. 검증 기록과 운영팀의 자료 요청은 `customer_report.json`에 남습니다. 이 파일에서 식별자를 제외한 오차 예시도 빼려면 `--config` JSON에 `"release_error_examples": false`를 지정합니다.

고객이 사용에 동의한 로컬 외부 표를 연결하려면 `--approved-local-tables approved-tables.json`으로 표와 조인 명세를 전달합니다. 1차 온톨로지에 원천 식별자와 사용 허가 정보를 제공하려면 `--approved-source-metadata approved-sources.json`을 추가합니다. 메타데이터의 `tables`에는 표 ID별 `source_url`과 `license`를 기록합니다. 사용 동의는 고객 합의에서 확인하고, 등록한 공개 시각으로 결정 당시 사용할 수 있었던 판본을 고릅니다. [로컬 표 연결 명세](docs/service-ontology-research.md#공개-데이터-자동-연결)

```json
{
  "source_artifact_id": "data-profile",
  "tables": {
    "rates": {
      "source_url": "urn:operator:rates",
      "license": "Operator-approved modeling use"
    }
  }
}
```

`--customer-card` 상담에서 로컬 표의 사용 범위를 합의하려면 같은 메타데이터에 `consultation_source_clocks`를 추가합니다. 승인한 로컬 표의 실제 공개일, 유효 기간, 적용 가능한 시각과 발행기관 근거의 SHA-256을 담습니다. 기존 상담 영수증을 `--agreement`로 전달하는 경우 영수증에 기록한 근거를 사용합니다. [공개 시점 메타데이터 예시](tests/local/test_step5_local_approval.py)

### 단계별 실행

예시의 `ontology.json`, `agreement.json`, `execution-config.json`, `development.csv`는 사용자가 준비할 입력입니다. 빈 파일이나 임의의 열 이름으로 실행할 수 없습니다. 온톨로지 JSON은 `ServiceOntology` 형식을 따릅니다. 실행 설정과 출력은 [구조 문서](docs/architecture.md#합의에서-실행-계약까지)를 참고하세요.

```powershell
# 온톨로지를 LinkML YAML로 내보내고 다시 검증
& $labPython -m harness ontology export-linkml --ontology ontology.json --output var/ontology.yaml
& $labPython -m harness ontology validate-linkml --input var/ontology.yaml

# 검증된 로컬 공개 자료를 재사용하고, 추가로 필요한 자료 목록 생성
& $labPython -m harness ontology enrich --ontology ontology.json --output-dir var/enrichment --offline

# 검토한 원천 명세로 시점에 맞는 학습 입력 생성
& $labPython -m harness model-lab prepare-data `
    --sources sources.json --recipe approved-recipe.json --output var/prepared

# 합의와 실행 설정으로 설계 패키지·실행 계약·심판 레시피 생성
& $labPython -m harness model-lab build-contract `
    --ontology var/ontology.yaml --agreement agreement.json `
    --config execution-config.json --output var/design

# 이미 확정된 분할 중 Search만 사용해 2차 온톨로지 분석
& $labPython -m harness ontology explore-search `
    --provider codex-cli --model $serviceModel `
    --design-package var/design/design_package.json `
    --contract var/design/execution_contract.json `
    --development development.csv --output-dir var/ontology-eda

# Search 분석을 이어 후보를 설계하고, 선정한 후보를 확인 평가
& $labPython -m harness model-lab design-run `
    --provider codex-cli --model $serviceModel `
    --design-package var/design/design_package.json `
    --contract var/design/execution_contract.json `
    --development development.csv --search-eda var/ontology-eda/search_eda `
    --output-dir var/design-run

# ready_for_holdout.json의 run_dir을 사용해 평가자 보류 CSV 채점
$ready = Get-Content -Raw var/design-run/ready_for_holdout.json | ConvertFrom-Json
& $labPython -m harness model-lab referee-evaluate `
    --run-dir $ready.run_dir --holdout evaluator/holdout.csv

# 준비된 CustomerFeedbackReport JSON으로 고객 보고서 생성
& $labPython -m harness customer-report --input customer-feedback.json `
    --md var/customer-report.md --html var/customer-report.html --pdf var/customer-report.pdf
```

`enrich --offline`은 HTTP 없이 검증된 자료를 재사용합니다. 온라인 연결에는 `--country`, 날짜·위치 등 원천별 조건을 지정합니다. 고객이 승인한 외부 표는 `--approved-local-tables`, 해당 표를 붙일 결정 원장은 `--base-csv`에 전달합니다. [공개 자료와 연결 명세](docs/service-ontology-research.md#공개-데이터-자동-연결)

Search 자료와 탐색 결과는 격리된 `search_workspace`에서 탐색합니다. Search와 확인 구간에서 통과한 후보의 상태는 `ready_for_holdout`입니다. 강한 단순 규칙을 권고하는 결과는 `deploy_rule`, 자료 보강이 필요한 결과는 `needs_enrichment`입니다. `design-run`을 이어갈 때는 입력과 출력 경로를 유지하고 `--resume`을 추가합니다.

첫 상담에서 고객이 수락한 범위를 확정합니다. 연구 중에는 고객에게 다시 묻지 않고, 확인하지 못한 조건과 필요한 자료를 보고서에 남깁니다. 첫 상담에서 규칙 사용이나 자료 보강을 선택하면 바로 상담 결과 보고서를 만듭니다.

모델 설계 AI는 추가 실험의 가치와 남은 예산을 보고 종료 시점을 정합니다. 기본 예산은 모델 설계 단계에 24시간, 입력과 출력 합계 100만 토큰입니다. Codex CLI 사용 시 프로그램은 요청 전 예산을 확인하고 응답 후 사용량을 집계하므로 마지막 응답에서 한도를 넘길 수 있습니다. `run-pipeline`과 `model-lab design-run`에서 `--max-runtime-seconds`와 `--max-tokens`로 조정할 수 있습니다. [예산 계산과 제한](docs/model-lab.md)을 참고하세요.

연속 실패 8회에서 중단하고, 라이브러리 요청은 기본 10회까지 받습니다. 승인 목록의 신규 라이브러리는 기본 설치할 수 있습니다. 단계별 `design-run`에서는 `--no-allow-library-install`로 끕니다. 고객이 수치 기준을 합의한 경우에만 `gate`와 `secondary_gates`로 등록합니다. 누수·재현성 검사와 최강 단순 규칙 대비 개선 검사는 계속 적용합니다.

PDF에는 Chrome 또는 Edge가 필요합니다. 필요하면 `--browser`로 실행 파일을 지정합니다. HTML만 만들 때는 `--pdf`를 뺍니다. 기존 실행 결과에는 `--from-run`, 생애주기 결과에는 `--from-lifecycle`을 사용할 수 있습니다.

## Windows 기본 실행과 Linux/WSL 선택

Windows에서는 `auto`가 `windows_guarded`를 선택합니다. 명시적으로 고정하려면 다음과 같이 설정합니다.

```powershell
$env:HARNESS_KITCHEN_BACKEND = 'windows_guarded'
.\scripts\smoke.ps1
```

`windows_guarded`는 Win32 Job Object, PID 핸드셰이크, 환경변수 화이트리스트, 임시 작업폴더와 최소 `mlkit` 노출을 사용합니다. **개인·실험 환경용 보호 실행기이며, 악성 코드를 완전히 격리하는 컨테이너나 별도 OS 계정은 아닙니다.** 네이티브 확장에는 현재 계정의 OS 접근 권한이 남습니다.

Linux는 기본으로 `linux_bwrap`를 사용합니다. Windows에서 WSL2의 Bubblewrap을 선택할 수도 있습니다. Linux 쪽에 Python·의존성과 `bwrap`가 따로 있어야 합니다.

```powershell
$env:HARNESS_KITCHEN_BACKEND = 'linux_bwrap'
$env:HARNESS_KITCHEN_WSL_DISTRO = 'Ubuntu' # 설치한 배포판 이름
$env:HARNESS_KITCHEN_PYTHON = '/home/<user>/harness-venv/bin/python'
```

설정과 보안 한계는 [Windows 실행 문서](docs/windows-runtime.md)에 있습니다. `smoke.ps1`은 검증 중에는 `windows_guarded`를 사용하고, 종료 후 원래 설정을 복원합니다.

## OpenAI API 또는 Codex CLI 연결

현재 개발과 벤치마크에는 Codex CLI를 사용합니다. 개별 실행에서는 OpenAI API도 선택할 수 있습니다. API 기반 서비스 배포는 향후 과제입니다.

**OpenAI API:** `OPENAI_API_KEY`를 PC 환경변수나 저장소 루트의 `.env.local`에 직접 설정합니다. `.env.example`의 변수 이름을 참고하세요. `.env.local`은 Git에서 제외됩니다. 키를 코드나 실행 기록에 쓰지 마세요.

```powershell
& $labPython -m harness doctor
& $labPython -m harness setup openai-check --model $serviceModel
```

`doctor`는 키의 존재만 확인하며 온라인 호출을 하지 않습니다. `openai-check`는 모델 정보 접근을 확인합니다. 실제 생성 검증은 별도입니다. 위 `design-run` 예시의 provider를 `--provider openai`로 바꾸면 API를 사용합니다. 실제 생성에는 계정의 사용량과 비용이 발생합니다.

**Codex CLI:** [공식 설치 안내](https://developers.openai.com/codex/cli)에 따라 CLI를 설치하고 로그인합니다.

```powershell
codex --version
codex login
```

`--provider codex-cli`는 CLI의 기존 로그인을 사용합니다. PATH에서 찾지 못하면 `--codex-executable 'C:\path\to\codex.exe'`를 지정합니다. 저장소 transport가 사용하는 `codex exec` 옵션을 지원하는 버전이 필요합니다. 각 요청은 새 임시 세션에서 역할별 문맥과 출력 스키마를 전달합니다. 이 경로에 별도 OpenAI API 키를 설정할 필요는 없습니다.

## 테스트와 문서

`.\scripts\smoke.ps1`은 `mlkit` import, 프롬프트, 통합 및 단계별 CLI, Windows 실행기, 반복 설계, LinkML과 Search EDA를 확인합니다. 외부 API 키나 실제 고객 데이터는 필요하지 않습니다. 다른 Python은 `-Python 'C:\path\to\python.exe'`로 지정합니다.

[Windows contracts](.github/workflows/windows-contracts.yml)는 Windows/Python 3.11에서 전체 의존성을 설치하고 핵심 계약 테스트를 실행합니다. 작업 제한은 10분입니다.

- [전체 구조](docs/architecture.md) · 세 가지 AI 역할과 프로그램, 실행 계약, ML 구성요소, 반복 설계.
- [Windows 실행](docs/windows-runtime.md): 보호 장치, Linux/WSL 전환, 보안 한계.
- [Model Lab 상세 사용법](docs/model-lab.md): 데이터 준비와 심판 명령.
- [상담과 온톨로지 지침](docs/service-ontology-research.md): 고객 합의와 자료 근거.

역할 지침은 `prompts/`, 스키마는 `schemas/`, 로컬 자료와 실행 기록은 `var/`에 둡니다. 저장소 루트는 `pyproject.toml`과 `prompts/manifest.json`으로 찾습니다. 다른 위치에서 실행할 때는 `HARNESS_PROJECT_ROOT`로 지정할 수 있습니다.
