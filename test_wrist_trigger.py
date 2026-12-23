import json
from pathlib import Path
from wrist_trigger import WristTrigger

folder = max(
    (Path.home() / "vla-linux").glob("wrist_trace_*"),
    key=lambda p: p.stat().st_mtime
)

trigger = WristTrigger()

print("Trace:", folder)

for line in (folder / "trace.jsonl").read_text().splitlines():

    if not line.strip():
        continue

    record = json.loads(line)

    if trigger.update(record):

        print("\n===== 보정 개입 감지 =====")
        print("Tick:", record["tick"])
        print("픽셀 오차:", record.get("error"))
        print("면적 비율:", record.get("area_ratio"))
        print("경계 여유:", record.get("margin"))
        print("그리퍼:", record.get("gripper_current"))
        print("관절 자세:", record.get("joint_pose"))
        print("보정 필요 상태 감지 완료")
        break

else:
    print("보정 개입 조건 미충족")
