"""Opt-in Windows guard check, limited to the bundled synthetic fixture."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-synthetic-only",action="store_true",required=True)
    cli.add_argument("--new-fixture-dir",type=Path,required=True)
    cli.add_argument("--expected-app-build-sha256",required=True)
    cli.add_argument("--expected-fixture-sha256",required=True)
    options=cli.parse_args()
    src=Path(__file__).resolve().parents[2]
    bounds=options.new_fixture_dir
    if (os.name!="nt" or not sys.flags.isolated or os.environ.get("GITHUB_ACTIONS")=="true"
            or not bounds.is_absolute() or bounds.resolve()!=bounds or bounds.exists()
            or bounds in (src,*src.parents) or src in bounds.parents
            or not all(re.fullmatch(r"[a-f0-9]{64}",value) for value in
                       (options.expected_app_build_sha256,options.expected_fixture_sha256))):
        cli.error("Needs a separately reviewed isolated Windows checkout and an unused external fixture directory.")
    test=src/"tests/local/test_fixed_development_signed_same_case.py"
    if sha256(test.read_bytes()).hexdigest()!=options.expected_fixture_sha256:
        cli.error("Fixture source fingerprint mismatch.")
    sys.path[:0]=[str(src/"src"),str(test.parent)]
    for key in tuple(os.environ):
        if key.upper() not in {"SYSTEMROOT","WINDIR","COMSPEC","PATH","PATHEXT","USERPROFILE","LOCALAPPDATA",
                              "PROGRAMDATA","TEMP","TMP","PROCESSOR_ARCHITECTURE","NUMBER_OF_PROCESSORS"}:
            del os.environ[key]
    os.environ["HARNESS_KITCHEN_BACKEND"]="windows_guarded"
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    from harness import dot_windows_private, studio_lifecycle
    from harness.model_lab import kitchen
    from harness.model_lab.runtime import select_backend
    from test_fixed_development_signed_same_case import genuine_windows_fixed_same_case

    if (studio_lifecycle.resume_contract()!=options.expected_app_build_sha256
            or select_backend()!="windows_guarded"
            or Path(kitchen.run_worker.__code__.co_filename).resolve()!=src/"src/harness/model_lab/_kitchen_sandbox.py"):
        cli.error("The expected Windows guarded build is unavailable.")
    with dot_windows_private.private_directory(bounds,create=True):
        pass
    os.environ["TMP"]=os.environ["TEMP"]=str(bounds)
    import tempfile
    tempfile.tempdir=None
    result=genuine_windows_fixed_same_case(bounds)
    measures=result["observations"]
    if len(measures)!=2 or result["official_evaluation"] is not False or result["model_exported"] is not False:
        raise RuntimeError("Unexpected synthetic test result.")
    print("AUTOML_NATIVE_FIXED_MULTICLASS_SIGNED_SAME_CASE_PASS "+json.dumps({
        "scope":"synthetic_fixture_only","app_role_replies":"scripted","actual_provider_calls":0,
        "backend":"windows_guarded","fits":len(measures),"metric":measures[0].objective_metric_id,
        "values":[item.value for item in measures],"official_evaluation":False,"model_exported":False,
    },sort_keys=True))


if __name__=="__main__":
    main()
