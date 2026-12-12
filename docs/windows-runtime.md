# Windows 실행기와 Linux/WSL 전환

Windows 기본 후보 실행기는 `windows_guarded`입니다. 현재 Windows Python으로 별도 작업 프로세스를 만들므로 WSL이나 Bubblewrap이 필요하지 않습니다. Linux에서는 `linux_bwrap`가 기본입니다.

## 백엔드 선택

`HARNESS_KITCHEN_BACKEND`는 `auto`, `windows_guarded`, `linux_bwrap` 중 하나입니다. 생략하면 `auto`입니다.

```powershell
$env:HARNESS_KITCHEN_BACKEND = 'windows_guarded'
.\scripts\smoke.ps1
.\.venv\Scripts\python.exe -c "from harness.model_lab.runtime import backend_info; print(backend_info())"
```

지원하지 않는 값, 잘못된 OS, Job Object 설정 실패는 오류로 처리합니다. 보호 장치를 끈 일반 프로세스로 자동 전환하지 않습니다.

## Windows 실행 순서

1. **임시 작업폴더:** 실행마다 `harness-kitchen-` 임시 폴더 아래 `work`, `tmp`, `mlkit`를 만듭니다. 작업 디렉터리는 `work`이며 종료 시 정리합니다.
2. **최소 코드 노출:** `components/`의 허용 파일만 `mlkit/harness/model_lab/components/`로 복사합니다. 호스트 심판·브로커·레지스트리는 복사하지 않습니다.
3. **환경변수 화이트리스트:** 부모에게서 `SYSTEMROOT`, `COMSPEC`, `WINDIR`, `OS`, `PROCESSOR_ARCHITECTURE`만 가져옵니다. PATH와 HOME·TMP·TEMP는 다시 만듭니다. API 키, `HARNESS_*`, `PYTHONPATH`를 그대로 전달하지 않습니다. BLAS·OpenMP와 워커 CPU 할당은 같은 스레드 상한을 사용합니다. 기본값은 `min(8, 사용 가능한 논리 CPU 수)`입니다. 부모에서 `HARNESS_WORKER_THREADS`로 상한을 설정할 수 있습니다.
4. **Python 시작 옵션:** `-I -s -S -P -B -X utf8`을 사용합니다. 호스트 `sys.path`나 editable 설치의 `.pth` 훅을 따라가지 않고, `mlkit`, 표준 라이브러리, DLL과 설치된 `site-packages` 경로를 직접 지정합니다.
5. **PID 핸드셰이크:** 작업 프로세스가 실제 PID를 4바이트로 먼저 보냅니다. 부모는 그 PID를 Win32 Job Object에 넣은 뒤 시작 신호 `G`와 입력을 보냅니다. 후보 코드와 외부 라이브러리는 신호 이전에 실행하지 않습니다. Windows 가상환경의 `python.exe`가 중간 실행기여도 실제 작업 프로세스를 제한합니다.
6. **실행과 정리:** AST 검사와 Python audit hook을 적용합니다. 부모는 시간·응답 크기를 확인합니다. 실패·초과·종료 시 Job의 프로세스를 종료하고 파이프와 임시 폴더를 정리합니다.

## Job Object와 추가 제한

| 장치 | 현재 동작 |
| --- | --- |
| 마지막 Job 핸들 닫힘 | `KILL_ON_JOB_CLOSE`로 연결된 프로세스 종료 |
| 프로세스 수 | `ActiveProcessLimit = 1`로 자식 프로세스 생성 제한 |
| 메모리 | 프로세스와 Job 전체에 같은 한도 적용; 작업 실행 기본값 4 GiB |
| 실행 시간 | 호출의 timeout을 부모가 감시하고 초과 시 종료 |
| 응답 파이프 | 최대 128 MiB; 초과 시 실패 |
| Python 검사 | 허용 import·AST와 audit hook으로 프로세스·소켓·레지스트리 등 접근 제한 |

`mlkit`는 설치 패키지명이 아니라 작업 프로세스에 보이는 임시 최소 패키지 폴더입니다. 허용 구성요소는 `contracts`, `features`, `preprocessing`, `targets`, `objectives`, `estimators`, `tuning`, `postprocessing`, `pipeline`입니다. 기준 목록은 `runtime/common.py`의 `COMPONENT_EXPORTS`입니다.

## 보안 한계

**`windows_guarded`는 통제된 개인·실험 환경용 보호 실행기입니다. 악성 사용자들이 코드를 제출하는 서비스용 보안 경계가 아닙니다.**

Job Object는 별도 OS 계정이나 파일시스템·네트워크 namespace를 만들지 않습니다. 임시 작업폴더와 좁힌 import 경로도 OS 접근 권한 차단은 아닙니다. Python 검사로 통제되지 않는 네이티브 확장에는 현재 계정의 파일·네트워크 등 OS 접근 권한이 남습니다. 환경변수에서 키를 제외해도 같은 계정이 읽을 수 있는 디스크의 비밀까지 격리되지는 않습니다.

신뢰할 수 없는 네이티브 코드나 여러 사용자의 적대적인 코드에는 별도 계정·VM·컨테이너 등 추가 경계가 필요합니다. `request_library` 설치도 호스트 환경을 바꾸므로 검토된 목록 안에서만 허용합니다.

## Linux 또는 WSL2의 `linux_bwrap`

Linux 실행기는 Bubblewrap namespace, 읽기 전용 마운트, 환경 초기화와 자원 제한을 사용합니다. `bwrap`, `/usr/bin/timeout`, Linux Python과 해당 Python의 ML 의존성이 필요합니다. OS가 사용자 namespace를 허용해야 합니다. 준비되지 않으면 오류로 끝나며 일반 실행으로 우회하지 않습니다.

### Linux/WSL 안에서 설치

Python 3.11과 venv 기능이 설치된 Ubuntu/Debian 계열의 예시입니다. 저장소 루트에서 실행합니다. Linux 환경은 Windows의 `.venv`와 별개입니다.

```bash
sudo apt-get update
sudo apt-get install -y bubblewrap
python3.11 -m venv "$HOME/harness-venv"
"$HOME/harness-venv/bin/python" -m pip install -e '.[dev,api,model-lab,research]'
export HARNESS_KITCHEN_BACKEND=linux_bwrap
export HARNESS_KITCHEN_PYTHON="$HOME/harness-venv/bin/python"
"$HARNESS_KITCHEN_PYTHON" -m harness model-lab --help
```

`--help`는 CLI 확인일 뿐 Bubblewrap 실행 검증은 아닙니다. 실제 후보를 실행해 OS 설정과 라이브러리 로드를 확인해야 합니다. Linux 네이티브 실행에서는 Python 경로를 생략하면 현재 Python을 사용합니다.

### Windows에서 WSL 작업 프로세스 선택

WSL2 배포판과 위 Linux 환경을 준비한 뒤 PowerShell에서 설정합니다.

```powershell
wsl --list --verbose
$env:HARNESS_KITCHEN_BACKEND = 'linux_bwrap'
$env:HARNESS_KITCHEN_WSL_DISTRO = 'Ubuntu'
$env:HARNESS_KITCHEN_PYTHON = '/home/<user>/harness-venv/bin/python'
# 이후 Windows Python으로 model-lab design-run 등 후보 실행 명령 호출
```

배포판을 생략하면 WSL 기본 배포판을 사용합니다. Windows에서 Linux Python 경로를 생략하면 `/usr/bin/python3`를 사용합니다. Windows의 ML 라이브러리는 WSL에서 사용할 수 없으므로 Linux에도 설치해야 합니다. Windows 구성요소 경로는 `/mnt/<drive>/...`로 옮겨 읽습니다. 로컬 절대 드라이브 경로를 사용하며 UNC는 지원하지 않습니다.

Windows 기본값으로 돌아오려면 다음과 같이 설정합니다.

```powershell
$env:HARNESS_KITCHEN_BACKEND = 'windows_guarded'
Remove-Item Env:HARNESS_KITCHEN_WSL_DISTRO -ErrorAction SilentlyContinue
Remove-Item Env:HARNESS_KITCHEN_PYTHON -ErrorAction SilentlyContinue
```

## 스모크와 CI의 범위

`.\scripts\smoke.ps1`은 `windows_guarded`를 강제로 선택하고 끝나면 기존 환경변수와 작업 디렉터리를 복원합니다. 환경 진단, 프롬프트 검증, 현재 CLI 도움말과 아래 테스트를 실행합니다.

- `test_windows_runtime.py`: 실제 Job Object, PID 시작 절차, 메모리·시간·응답 제한, 최소 환경, 후보 실행과 재로드.
- `test_design_controller.py`: 반복 설계, 요청 제한, 피드백·재개 계약.
- `test_linkml_ontology_tools.py`: LinkML 왕복 변환과 온톨로지 조작 도구.
- `test_design_package.py`: 합의·온톨로지에서 실행 계약으로 연결.

GitHub Actions는 구성요소, 후보 조립, 주방 실행·재생, 브로커, 서비스 온톨로지, 자료 보강, Model Lab 계약, 고객 보고서 테스트를 더합니다. 이 검증은 외부 LLM 호출, 실자료 학습, Linux/WSL 실행의 성공을 뜻하지 않습니다.
