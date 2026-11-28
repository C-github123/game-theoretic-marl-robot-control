"""Seal the incomplete report and its audit artifacts without any GPU operation."""
import ast
import collections
import datetime
from pathlib import Path

from common import HERE, read_csv, read_json, sha, verify_protocol, verify_evaluation_source, write_json


def main():
    verify_protocol();verify_evaluation_source()
    audit=read_json(HERE/"interruption.json")
    rows=read_csv(HERE/"task_inventory_at_stop.csv")
    assert dict(collections.Counter(r["status"] for r in rows))==audit["counts"]
    assert len(rows)==384 and len(read_csv(HERE/"completed_validation_at_stop.csv"))==280
    assert audit["registration_unchanged"] and audit["evaluation_source_unchanged"] and audit["all_own_gpu_processes_absent"]
    assert audit["protected_files_unchanged"]==4746
    assert audit["analysis_script_sha256"]==sha(HERE/"audit_interruption.py")
    for path in HERE.glob("*.py"):
        ast.parse(path.read_text(),filename=str(path))
    report=(HERE/"report.md").read_text()
    assert "280/384" in report and "尚缺 104" in report and "未运行正式描述统计或假设检验" in report
    assert "本补充实验是在看过主评测结果后设计的；推扰档位在运行前固定，未根据结果调整。" in report
    assert not (HERE/"completion.json").exists() and not (HERE/"statistics_manifest.json").exists()
    assert not (HERE/"seed_metrics.csv").exists() and not (HERE/"figs").exists()
    files=[p for p in HERE.iterdir() if p.is_file()]
    result=dict(status="VERIFIED_INCOMPLETE_ARCHIVE",sealed_at=datetime.datetime.now().astimezone().isoformat(),
        task_status=audit["counts"],report_sha256=sha(HERE/"report.md"),formal_statistics_not_run=True,
        file_sha256={p.name:sha(p) for p in sorted(files)},verification_scope="Archive consistency; completed task records and old-file hashes were independently checked by audit_interruption.py")
    write_json(HERE/"interruption_artifact_manifest.json",result)
    print("PASS: incomplete archive sealed; 280 completed, 1 failed, 3 interrupted, 100 not started; no formal statistics")


if __name__=="__main__":
    main()
