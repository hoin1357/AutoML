
# 의사결정 연구하네스

고객이 **언제 무엇을 결정하고 어떤 행동을 바꿀지**에서 출발해, 같은 조건에서 규칙과 모델을 비교하는 연구용 프로그램입니다. 상담 프롬프트의 현재 버전은 **2.4.0**입니다. 현재 실행 경로는 4세대 고정 심판·자유 주방과 온톨로지 생애주기입니다.

| 레이어 | 맡은 일 |
| --- | --- |
| 상담 LLM | 원천이 가진 정보, 공통 키, 외부 보강과 집계 후보를 보고 고객과 행동 단위를 합의합니다. 필수 정보가 없으면 규칙이나 자료 수집을 제안합니다. |
| 모델링 LLM | 온톨로지에서 사용할 수 있는 입력과 정답을 골라 가설, 비교할 규칙, 오류 비용을 제안합니다. 다음 제안에는 개발 결과의 집계만 전달합니다. |
| Model Lab | 승인된 레시피로 집계와 시점 조인, 과거 특성을 만들고 같은 검증 구간에서 규칙과 모델을 평가합니다. 결과로 ML 채택, 규칙 채택, 자료 보강 후 재검토 중 하나를 기록합니다. |

고정 심판이 평가를 맡고 자유 주방이 격리된 프로세스에서 후보를 실행합니다. 업무에 적용할 때는 채택 근거와 보류 구간 결과를 각각 확인하세요. [Model Lab 사용법](docs/model-lab.md) · [상담과 온톨로지 지침](docs/service-ontology-research.md)

## Windows에서 실행

PowerShell에서 프로젝트 루트로 이동한 뒤 실행합니다. 네이티브 CPython 3.11을 사용합니다.

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\python.exe -m harness --help
.\.venv\Scripts\python.exe -m harness model-lab --help
.\.venv\Scripts\python.exe -m harness prompts validate
.\scripts\smoke.ps1
```

Windows의 후보 실행은 현재 Windows Python과 Job Object를 사용하는 `windows_guarded`가 기본입니다. Linux와 선택적 WSL 실행은 `linux_bwrap`을 사용합니다. 환경 설정과 보호 범위는 [Model Lab 사용법](docs/model-lab.md)을 따릅니다.

## OpenAI 연결

프로젝트 루트의 `.env.local` 또는 로컬 환경변수에 `OPENAI_API_KEY`를 설정합니다. `.env.example`에는 변수 이름만 있습니다. 모델 접근 확인은 모델 정보만 조회하며 상담이나 리포트를 생성하지 않습니다. Structured Outputs 어댑터의 실제 역할 호출과 비용 검증은 별도 단계입니다.

```powershell
.\.venv\Scripts\python.exe -m harness doctor
.\.venv\Scripts\python.exe -m harness setup openai-check --model <model_id>
```

## 구현 범위

- 상담 브로커의 역할별 입력 제한, 고객 합의와 설계 조건 검증.
- 원천 프로파일, 승인된 온보딩, 시점이 맞는 공개 자료 보강과 현장 자료 요청.
- 고정 심판·자유 주방, 표준 모델 비교, 후보 보완과 혼합, 챔피언 감시와 교체 판단.
- 온톨로지 버전 원장, D35 생애주기 실행, 고객용 HTML·PDF 보고서.

`prompts/`와 `schemas/`는 역할 계약을 보관합니다. `var/`는 기존 실행 기록과 자료를 보관합니다. 프로젝트 루트는 `pyproject.toml`과 `prompts/manifest.json`으로 찾으며, 다른 작업 폴더에서는 `HARNESS_PROJECT_ROOT`로 지정할 수 있습니다.

[Model Lab 사용법](docs/model-lab.md) · [서비스 조사와 평가 지침](docs/service-ontology-research.md) · [프롬프트 압축 검증 기록](docs/prompt-compression-audit.md)
