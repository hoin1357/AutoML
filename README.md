# 4세대 범용 의사결정 AutoML 하네스

고객이 **언제, 무엇을 보고, 어떤 행동을 결정할지**부터 정합니다. LLM이 데이터의 뜻과 모델을 설계하고, 프로그램이 같은 기준으로 규칙과 모델을 비교합니다. 자료가 부족하거나 모델이 필요하지 않으면 자료 보강이나 규칙 사용을 제안합니다.

패키지 버전은 **3.0.0**입니다. ‘4세대’는 구조의 세대를 뜻합니다. 기존 설치와 import 호환성을 위해 배포 이름 `shopping-research-harness`와 Python 모듈 `harness`를 유지합니다.

## 네 축으로 보는 구조

**상담 LLM → LinkML 온톨로지 LLM → 모델 설계 LLM → 프로그램(심판·실행기)**

| 축 | 맡는 일 |
| --- | --- |
| 상담 LLM | 고객과 결정 대상·시점·행동·실수 비용·자료 사용 범위를 합의합니다. |
| LinkML 온톨로지 LLM | 조작 도구로 데이터의 뜻·관계·사용 가능 시점을 기록합니다. DuckDB로 조인과 과거 시점 연결을 확인합니다. |
| 모델 설계 LLM | 전용 ML 라이브러리 import, 소스 복사 후 수정, 자유 코드로 후보를 만듭니다. 필요한 라이브러리는 `request_library`로 요청합니다. |
| 프로그램 | 합의를 실행 계약으로 바꾸고 고정된 심판이 후보를 평가합니다. 기본 Windows 실행기가 별도 프로세스에서 후보를 실행합니다. |

설계의 자유는 평가 기준을 바꿀 권한을 뜻하지 않습니다. 승인된 입력, 개발·확인·보류 구간, 통과 기준은 프로그램이 검사합니다. [전체 구조와 코드 위치](docs/architecture.md)

## Windows 설치와 빠른 확인

64비트 Windows와 **CPython 3.11**을 권장합니다. PowerShell에서 저장소 루트로 이동해 실행합니다. 기본 실행에는 WSL이 필요하지 않습니다.

```powershell
.\scripts\setup.ps1
.\scripts\smoke.ps1
```

`setup.ps1`은 `.venv`를 만들고 전체 선택 의존성을 설치합니다. 이미 가상환경이 있다면 해당 환경을 활성화한 뒤 직접 설치할 수도 있습니다.

```powershell
python -m pip install -e ".[dev,api,model-lab,research]"
python -m harness doctor
python -m harness prompts validate
```

LinkML 런타임과 DuckDB, scikit-learn, LightGBM, CatBoost, XGBoost, statsmodels를 포함합니다. 새 ML 라이브러리 5종은 **Optuna, StatsForecast, SHAP, MAPIE, category_encoders**입니다. 설치만으로 API 호출이나 모델 학습을 시작하지 않습니다.

아래 예시는 저장소 `.venv`의 Python을 사용합니다.

```powershell
$labPython = '.\.venv\Scripts\python.exe'
& $labPython -m harness ontology --help
& $labPython -m harness model-lab --help
```

## 핵심 CLI

예시의 `ontology.json`, `agreement.json`, `execution-config.json`, `development.csv`는 사용자가 준비할 입력입니다. 빈 파일이나 임의의 열 이름으로 실행할 수 없습니다. 온톨로지 JSON은 `ServiceOntology` 형식을 따릅니다. 실행 설정과 출력은 [구조 문서](docs/architecture.md#합의에서-실행-계약까지)를 참고하세요.

```powershell
# 온톨로지를 LinkML YAML로 내보내고 다시 검증
& $labPython -m harness ontology export-linkml --ontology ontology.json --output var/ontology.yaml
& $labPython -m harness ontology validate-linkml --input var/ontology.yaml

# 검증된 로컬 공개 자료를 재사용하고, 추가로 필요한 자료 목록 생성
& $labPython -m harness ontology enrich --ontology ontology.json --output-dir var/enrichment --offline

# 합의와 실행 설정으로 설계 패키지·실행 계약·심판 레시피 생성
& $labPython -m harness model-lab build-contract `
    --ontology var/ontology.yaml --agreement agreement.json `
    --config execution-config.json --output var/design

# 실제 LLM으로 반복 설계하고, 선택한 후보 한 개를 확인 평가
& $labPython -m harness model-lab design-run `
    --provider codex-cli --model <model_id> `
    --design-package var/design/design_package.json `
    --contract var/design/execution_contract.json `
    --development development.csv --output-dir var/design-run `
    --max-turns 8 --max-candidates 5

# 준비된 CustomerFeedbackReport JSON으로 고객 보고서 생성
& $labPython -m harness customer-report --input customer-feedback.json `
    --html var/customer-report.html --pdf var/customer-report.pdf
```

`<model_id>`는 실제 사용 가능한 모델 이름으로 바꿉니다. `enrich --offline`은 HTTP 요청을 하지 않습니다. 새 공개 자료를 받으려면 `--offline`을 빼고 `--country`, 날짜·위치 등 원천별 조건을 지정합니다. 모든 자료가 자동으로 채워지는 것은 아니며, 연결 검증과 고객의 원천 거절 조건을 따릅니다.

`build-contract`는 기존 출력 계약을 덮어쓰지 않습니다. `design-run`의 `ready_for_holdout`는 보류 평가 준비 상태이며, 보류 성능이나 운영 채택을 뜻하지 않습니다. 같은 실행을 이어갈 때는 입력과 출력 경로를 유지하고 `--resume`을 추가합니다.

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

**OpenAI API:** `OPENAI_API_KEY`를 PC 환경변수나 저장소 루트의 `.env.local`에 직접 설정합니다. `.env.example`의 변수 이름을 참고하세요. `.env.local`은 Git에서 제외됩니다. 키를 코드나 실행 기록에 쓰지 마세요.

```powershell
& $labPython -m harness doctor
& $labPython -m harness setup openai-check --model <model_id>
```

`doctor`는 키의 존재만 확인하며 온라인 호출을 하지 않습니다. `openai-check`는 모델 정보 접근을 확인합니다. 실제 생성 검증은 별도입니다. 위 `design-run` 예시의 provider를 `--provider openai`로 바꾸면 API를 사용합니다. 실제 생성에는 계정의 사용량과 비용이 발생합니다.

**Codex CLI:** [공식 설치 안내](https://developers.openai.com/codex/cli)에 따라 CLI를 설치하고 로그인합니다.

```powershell
codex --version
codex login
```

`--provider codex-cli`는 CLI의 기존 로그인을 사용합니다. PATH에서 찾지 못하면 `--codex-executable 'C:\path\to\codex.exe'`를 지정합니다. 저장소 transport가 사용하는 `codex exec` 옵션을 지원하는 버전이 필요합니다. 각 요청은 새 임시 세션에서 역할별 문맥과 출력 스키마를 전달합니다. 이 경로에 별도 OpenAI API 키를 설정할 필요는 없습니다.

## 테스트와 문서

`.\scripts\smoke.ps1`은 환경·프롬프트·현재 CLI와 Windows 실행기, 반복 설계 컨트롤러, LinkML 도구, 설계 패키지를 검사합니다. 외부 API 키나 실제 고객 데이터는 필요하지 않습니다. 다른 Python은 `-Python 'C:\path\to\python.exe'`로 지정합니다.

[Windows contracts](.github/workflows/windows-contracts.yml)는 Windows/Python 3.11에서 전체 의존성을 설치하고 핵심 14개 테스트 파일을 실행합니다. pip 캐시와 스레드 수 제한을 사용하며, 5~10분 내 검증을 목표로 작업 제한을 10분으로 설정합니다. 실제 시간은 러너와 다운로드 상태에 따라 달라집니다.

- [전체 구조](docs/architecture.md): 네 축, 실행 계약, ML 구성요소, 반복 설계.
- [Windows 실행](docs/windows-runtime.md): 보호 장치, Linux/WSL 전환, 보안 한계.
- [Model Lab 상세 사용법](docs/model-lab.md): 데이터 준비와 심판 명령.
- [상담과 온톨로지 지침](docs/service-ontology-research.md): 고객 합의와 자료 근거.

역할 지침은 `prompts/`, 스키마는 `schemas/`, 로컬 자료와 실행 기록은 `var/`에 둡니다. 저장소 루트는 `pyproject.toml`과 `prompts/manifest.json`으로 찾습니다. 다른 위치에서 실행할 때는 `HARNESS_PROJECT_ROOT`로 지정할 수 있습니다.
