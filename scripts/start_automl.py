"""Interactive Windows entry point for the existing research and prediction commands."""

import json
import os
from datetime import datetime
from pathlib import Path

from harness.cli import create_parser, execute
from harness.paths import project_root
from harness.setup import _local_settings


def new_request(dialog, root):
    settings = {**_local_settings(root), **os.environ}
    provider = settings.get("AUTOML_PROVIDER")
    model = (settings.get("AUTOML_MODEL") or "").strip()
    if provider not in {"openai", "codex-cli"} or not model:
        print("운영자에게 AI 설정을 요청하세요. AUTOML_PROVIDER와 AUTOML_MODEL이 필요합니다.")
        return 1
    args = ["run-pipeline", "--interactive", "--no-public-data", "--skip-holdout",
            "--provider", provider, "--model", model]
    if config := settings.get("AUTOML_CONFIG"):
        path = root / config
        if not path.is_file():
            print("운영자가 지정한 분석 설정 파일을 찾지 못했습니다. AUTOML_CONFIG를 확인하세요.")
            return 1
        args.extend(["--config", str(path)])

    print("이 메뉴는 개발 검증까지만 진행합니다. 공식 최종평가는 Studio에서 진행하세요.")
    print(f"새 의뢰에는 {provider}의 {model}을 사용하며 비용이 발생할 수 있습니다.")
    print("상담 내용과 데이터 일부가 AI 제공자에게 전송될 수 있습니다.")
    print("개인정보를 제거하고 전송이 허용된 UTF-8 CSV만 선택하세요.")
    if input("동의하고 계속하려면 ‘동의’를 입력하세요.\n> ").strip() != "동의":
        return 0
    data = dialog.askopenfilename(title="분석할 자료 선택", filetypes=[("CSV 파일", "*.csv")])
    if not data:
        return 0
    folder = dialog.askdirectory(title="새 의뢰 결과를 보관할 폴더 선택", mustexist=True)
    if not folder:
        return 0
    run = Path(folder) / datetime.now().strftime("AutoML-%Y%m%d-%H%M%S")
    print(f"결과 폴더\n{run}")
    execute(create_parser().parse_args([*args, "--data", data, "--output-dir", str(run)]), root)
    return 0


def reuse(dialog, root):
    folder = dialog.askdirectory(title="이전 의뢰의 결과 폴더 선택", mustexist=True)
    if not folder:
        return 0
    run = Path(folder)
    if run.name == "08_report":
        run = run.parent
    report = run / "08_report" / "customer_report.html"
    summary_path = run / "pipeline_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_bytes())
        status = summary.get("status")
        if status == "declined":
            print("고객이 제안을 거절해 상담에서 종료된 의뢰입니다.")
            return 0
        if status in {"running", "failed"}:
            labels = {
                "reserve_data": "검증 자료 분리", "intake": "상담 및 자료 확인", "build_package": "입력 자료 준비",
                "design_splits": "평가 기준 확정", "search_eda": "데이터 분석", "design_run": "모델 실험",
                "holdout": "최종 독립 평가", "customer_report": "보고서 작성",
            }
            stage = next((labels.get(name) for name, item in summary["stages"].items()
                          if item["status"] == status), None)
            print(f"마지막으로 기록된 단계는 {stage or '준비'}입니다.")
            print("실행 창에서 진행 상황을 확인하세요." if status == "running" else "작업이 중단됐습니다. 운영자에게 문의하세요.")
            return int(status == "failed")
    if not report.is_file():
        print("보고서가 없습니다. 분석이 끝난 의뢰의 결과 폴더를 선택하세요.")
        return 1
    print(f"이전 보고서\n{report}")
    template = report.with_name("input_template.csv")
    if not template.is_file():
        print("새 자료에 적용할 수 있는 입력 양식이 없습니다. 보고서의 권고를 확인하세요.")
        return 0
    print(f"다음 양식에 맞춘 새 CSV를 선택하세요. 예측을 건너뛰려면 취소하세요.\n{template}")
    data = dialog.askopenfilename(title="새 예측 자료 선택", filetypes=[("CSV 파일", "*.csv")])
    if not data:
        return 0
    output = dialog.asksaveasfilename(title="새 예측 결과 저장", initialfile="예측결과.csv",
                                      defaultextension=".csv", filetypes=[("CSV 파일", "*.csv")])
    if not output:
        return 0
    if Path(output).exists():
        print("기존 파일은 덮어쓰지 않습니다. 새로운 파일 이름을 지정하세요.")
        return 1
    args = ["predict", "--run-dir", str(run), "--data", data, "--output", output]
    result = execute(create_parser().parse_args(args), root)
    print(f"{result['rows']}건을 입력 순서대로 예측했습니다.")
    if "actions" in result:
        print(f"검토 대상은 {result['actions']}건입니다. action이 1인 행을 priority 순으로 확인하세요.")
    print(f"예측 결과를 저장했습니다.\n{output}")
    return 0


def main():
    from tkinter import filedialog

    print("AutoML\n원본 자료와 상담 기록이 담긴 실행 폴더와 로그는 공유하지 마세요.")
    choice = input("1. 새 의뢰\n2. 진행 상황과 이전 보고서 확인 및 새 자료 예측\n그 밖의 입력은 종료\n> ").strip()
    if choice == "1":
        return new_request(filedialog, project_root())
    if choice == "2":
        return reuse(filedialog, project_root())
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\n입력을 중단했습니다.")
        raise SystemExit(1)
    except Exception:
        print("작업을 완료하지 못했습니다. 파일과 설정을 확인하고 문제가 계속되면 운영자에게 문의하세요.")
        raise SystemExit(1)
