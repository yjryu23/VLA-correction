# VLA 시각 보정 연구 인수인계 — 2026-12-23 종료 기준

> 이 문서를 내일 새 GPT 채팅 첫 메시지로 사용하세요. 작성 기준: 12월 23일 실제 사용자 터미널 로그와 보관된 Python 소스. 장비 자체는 작성자가 원격으로 재확인하지 못했으며, 최종 수정본의 하드웨어 결과는 아직 없음. 아래에서 실측 / 후보 / 오프라인 테스트 / 미검증을 구분한다.

## 0. 새 GPT에게 가장 먼저 전달할 지시

나는 서강대 학부생 팀의 SO-101 follower 로봇팔 프로젝트를 이어서 진행하려고 한다. 목표는 W8A8 양자화 SmolVLA의 큐브 파지 실패를 시각 보정으로 개선하는 것이다. 지금은 연구 결과를 새로 만드는 것보다 이미 확보한 결과를 이용해 통합 보정을 실제 장비에서 실행시키는 것이 최우선이다.

- **HOME 절대 사용 금지**: 저장된 HOME 불러오기, 위치 일치 강제, HOME 등록/재등록, 자동 복귀, HOME 기반 경로 생성 전부 금지. 이전 v25/v26 HOME 기반 접근은 중단했다. 현재 자세를 기준으로만 작업한다.
- leader 없이 follower만 사용한다. 정상적으로 된 캘리브레이션을 반복하지 않는다. 이미 토크가 정상인 경우 불필요한 토크 초기화 금지.
- 실제 장비 안전과 데이터 품질 조건을 구분한다. 측정 자세 차이, 작은 시각 오차 등은 무조건 실행 차단할 이유가 아니다. 다만 모터 한계, 충돌, 낙하, 실제 움직임/부하 이상, 목표값 변경, 오래된 명령 재생은 가볍게 넘기면 안 된다.
- 동일한 실패가 반복되면 허용치만 계속 올리지 말고 원인을 계측하여 구조적으로 바꾼다. 새 실험의 성공/중단 기준을 먼저 정한다.
- 이미 확보한 Pan/Jacobian 결과는 활용한다. 의미 없는 8회 재측정은 하지 않는다. 새 환경/카메라/큐브 위치 변경 시에는 참조 특징을 다시 확보하고 필요한 국소 검증만 한다.
- 코드 작성 시 먼저 실제 로컬 소스와 오류 발생 함수 확인. 최신 파일 이름을 확인하고, 예전 파일로 되돌아가지 않는다. 하드웨어 테스트를 하지 않았으면 했다고 주장하지 않는다. 실행 명령을 복사 가능한 형태로 주고 기존 결과 폴더를 덮어쓰지 않는다.
- 첫 목표: 최신 `rollout_pan_elbow_settle.py`로 안전한 TAKE/HOLD/READY 통과 및 첫 보정 기록. 두 번째 목표: RESUME 이후 fresh inference와 실제 큐브 파지/들기. 실패 시 해당 단계 로그에 맞춰 수정.

## 1. 연구 목표, 현재 결론

연구 질문: CPU 등 제한된 자원에서 W8A8 양자화 VLA가 발생시키는 큐브 접근/파지 오차를 경량 시각 피드백으로 줄일 수 있는가?

기본 구조: W8A8 접근 → 수동 TAKE로 정책 명령 중지 → 현재 자세 정착 확인 → top camera 특징 오차 계산 → 필요한 Pan 양/음 및 Elbow 양 방향 보정 → 실제 오차 확인 → 기존 action chunk/보간 상태 리셋 → W8A8 새 추론으로 파지.

현재까지 확인한 것:
- Pan 단독 Jacobian 추정, 독립 검증에서 영상 오차 67.49% 감소.
- Wrist flex는 top camera 특징에 대한 관측성이 너무 낮아 두 번째 축으로 폐기.
- Elbow + 방향은 반복 측정에서 실제 움직임 및 영상 변화 확인. 음 방향은 같은 오차로 두 차례 실패, 해결을 보류하고 단방향 제약 채택.
- Pan + Elbow 후보 J 조건수 6.38 (기존 Pan + Wrist flex 126.15).
- 별도 보정 검증에서 영상 오차 42.325 → 35.469 → 33.557 px, 총 20.71% 감소. 마지막 결과는 오류 이후 읽기 전용 복구 촬영으로 확보. Elbow 이동 중 lift/wrist도 조금 움직였으므로 순수 Elbow 효과로 단정 금지.
- W8A8 로딩 및 접근 성공. TAKE 처리 성공. 그러나 통합 실행은 아직 handoff 단계에서 종료했으며, **통합 보정 / 통합 후 정책 재개 / 실제 파지 성공은 확인되지 않음**.
- 최신 settle 수정본은 문법과 내장 모의 테스트 통과. 실제 장비에서는 아직 실행하지 않았음(인수인계 시점).

## 2. 환경 및 하드웨어

| 항목 | 실제 작업 환경 |
|---|---|
| OS | Windows + Ubuntu WSL, 터미널 `(lerobot) (vla-linux)` |
| 작업 디렉터리 | `~/vla-correction` |
| GitHub | `https://github.com/yjryu23/VLA-correction` (기존 대화에서 확인한 저장소, 내일 실제 remote 확인) |
| LeRobot 소스 | `~/lerobot/src/lerobot` (별도 checkout, 프로젝트 Git과 다를 수 있음) |
| 모델 | SmolVLA, W8A8 quantized |
| recipe/export | `~/vla-linux/w8a8_uniform` |
| checkpoint | `~/vla-correction/w8a8_compat` |
| CPU threads | 4 |
| action chunk | `--policy.n_action_steps=50`, sync inference |
| task | `Pick up the cube` |
| follower | SO-101, `/dev/ttyACM0`, `my_follower`, `use_degrees=True` |
| camera | top `/dev/video0`, wrist `/dev/video2`, 640×480 MJPG 30fps |
| rename map | top→`observation.images.camera1`, wrist→`observation.images.camera2` |
| torque/mode | 정상 실행시 torque 6개 모두 1, Operating_Mode 모두 0(position) |
| gripper | 정규화된 값(각도와 동일 취급 금지), 실제 열린 상태를 사람이 확인 |

관절 배열 순서 고정:
`[shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos, wrist_roll.pos, gripper.pos]`.
앞 5개는 degree, 마지막은 gripper 정규화 단위. 1 encoder count ≈ 360/4095 = 0.087912° (이 실험의 로그/코드 기준). 로봇이 예전에 torque release 때 낙하한 사례가 있으므로 팔 전체를 기계적으로 지지하고 실험실 안전 절차 준수. 과거 움직이는 상태 handoff에서 약 35° 급변 기록이 있으므로 움직이는 팔에서 목표값을 덮어쓰지 않는다. STOP 파일은 추가 명령을 중지하는 소프트웨어 장치일 뿐 물리적 비상정지가 아니며, 프로세스 종료 후에도 기존 목표와 토크가 남을 수 있다. 전원/토크 차단 시 낙하 위험. 사람 손을 구동 경로에 두지 않는다.

## 3. 시각 특징과 데이터 처리

Top camera에서 핑크/파랑 마커와 초록 큐브를 HSV segmentation으로 검출한다. `topcam_detect.py`는 contour 면적 및 중복 후보를 검사한다. 핑크 p, 파랑 b, 큐브 c, u=(p-b)/||p-b||, v=(-u_y,u_x), feature f=[(c-b)·u,(c-b)·v]. 단위 pixel. 목표 e=f_target-f_current, 실제 이동 dq로 df ≈ J dq.

마커가 손끝에 정확히 있지 않으므로 top camera 특징은 실제 3D 위치, 높이, 그리퍼 방향 또는 파지 성공을 완전히 나타내지 않는다. Wrist camera/육안으로 높이와 전후 위치를 별도 확인한다. 특히 좌우는 맞았는데 큐브를 전후 방향으로 찌르는 현상이 있었음. 높이 확인 없이 Elbow +가 언제나 파지에 유리하다고 가정하지 않는다.

- 실제 설치된 keyboard08 코드: 30프레임 중 마커 유효성 및 관절 안정성 확인. 최초에는 실제 큐브 관측(최소 5 프레임), 이후 고정 anchor 사용. cube 0/30이어도 카메라/큐브가 고정되고 마커가 검출되면 계속할 수 있다.
- 큐브 중심 검출이 가려짐에 따라 3~8px, 이전엔 18.75px 변했다. 실제 위치 이동과 검출 중심 변화를 동일시하지 않는다. 사용자는 최신 검증에서 큐브를 건드리지 않았다고 확인. 실제 장면이 바뀌면 고정 anchor 무효, 재참조 필요.
- 기존 Pan anchor `[237.915,211.26]`, 최신 Pan+Elbow anchor `[229.15,214.205]`. 혼용 금지. 접근 시작 최신 관측 `[222.68,201.165]`였으므로 새 작업 세션에서 이미지로 실제 동일 장면인지 확인 필요. 코드에서 경고만 기록하는 것은 위치 동일성 증거가 아니다.
- 최신 목표 파일 `jacobian_runs/pan_elbow_target01/target/sample.json`: operator-verified pregrasp reference, 저장된 pose `[6.6373626374,27.6923076923,-16.0439560440,87.3406593407,-14.1978021978,42.0106524634]`. **실제 파지 성공 기준으로 검증된 것은 아니다.** 참조 파일 내 `feature_median` 사용, 값을 추측하지 않는다.

## 4. 실측 기록 — Pan + Wrist flex 초기 방식

`jacobian_runs/keyboard08/jacobian.json`: 8개 유효 샘플(Pan 4, wrist flex 4), 실제 dq로 추정.

```
J = [[0.501282422938787, 0.03652814316427741],
     [-5.05419871792072, 0.03966460961344955]]
condition = 126.15
fit_rmse = 0.16545 px
LOO = 0.2195 px
```
Pan 열 norm≈5.079 px/deg, wrist flex≈0.054 px/deg, 약 94배 차이. Pan 실제 변화 평균 약 8.27px, wrist 약 0.1px. 초기 0.75° 시험에서 실제 0.088° 수준으로 작았고 2° 시험으로 개선. Wrist flex를 계속 크게 움직이기보다 관측 가능한 Elbow 선택.

독립 Pan 검증 `jacobian_runs/pan_validate01/validation.json` (`pan_validate_once.py`):
- Pan J=[0.5012824,-5.0541987], anchor=[237.915,211.26].
- 참조 특징=[21.6374371,92.6149986], 참조 차이 0.2004px.
- perturb 실제 −1.142857°, prediction error 0.16949px.
- 보정 제안 +1.17584°, 실제 +0.791209°.
- 전체 오차 5.97215 → 1.94173px, 투영 오차 5.97209 → 1.93284px, 67.48694% 감소.
- 별도 국소 영상 검증 1회이지 실제 W8A8 파지 개선 증거는 아님.

## 5. Elbow 후보 시험 → 단방향 선택

`elbow_pilot.py`, `jacobian_runs/elbow01`:
- +1.934° 요청, 실제 +2.198°, df=[1.90557,-3.14978], 독립 변화 1.585px.
- −2.022° 요청, 실제 −0.176°, residual −1.846°, tracking failure.
- `elbow_resume.py`는 이전 측정 자세와 현재 자세가 달라서 resume 차단(실제 약 22° Elbow 차이). 현재 자세로 새 `elbow02` 실행했지만 음 방향에서 동일한 −0.176° 움직임으로 실패.
- 원인 미확정: 마찰, 불감대, 하중/중력, 모터 제한, 제어/목표값 전달 등을 의심. 동일 숫자는 코드/양자화된 레지스터 처리 문제 가능성도 배제 못함. 진단 레지스터 출력은 아직 확보하지 않았음. 음 방향 문제를 해결하려 무작정 각도를 키우지 않는다.
- 연구 목적상 Elbow + 방향만 쓰기로 전환. 물리적으로 어느 방향이 아래로 가는지는 실제 자세에 따라 확인 필요.

`elbow_positive.py --root jacobian_runs/elbow_positive01 --step 2.0` 성공:

| axis | requested | actual dq | df | residual |
|---|---:|---:|---|---:|
| elbow + | +1.934° | +2.021978° | [1.740527,-1.842249] | −0.088° |
| pan + | +1.934° | +1.582418° | [0.324833,-8.019640] | +0.352° |

`jacobian_runs/elbow_positive01/positive_result.json`:
```
axes = [shoulder_pan.pos, elbow_flex.pos]
J = [[0.2052762620719933, 0.8608042342266109],
     [-5.067966828044841,-0.9111123951962998]]
anchor = [229.15,214.205]
singular_values = [5.161700749447643,0.8089383248601678]
condition = 6.380833483615564
elbow_perp_px_per_deg = 0.8232249125680163
elbow_perp_observed_px = 1.6645426803573078
status = candidate_only
initial_pose = [5.054945,27.604396,-18.065934,87.428571,-14.197802,41.944075]
final_pose = [6.637363,27.692308,-16.043956,87.340659,-14.197802,42.010652]
```
두 관절을 인접한 자세에서 한 번씩 측정한 finite difference 후보. condition 약 94.9% 감소했지만 모델의 전역 유효성이나 반복 재현성 증거는 아님. 두 번째 이미지의 검출 중심 차이 8.31px, 실제 장면 고정 여부는 운영자/사진 검토. 연구 결론을 과장하지 말 것.

## 6. 최신 독립 검증의 과정과 결과

`pan_elbow_validate.py target --root jacobian_runs/pan_elbow_target01` 저장.
`pan_elbow_validate01` READY 직후 `small_error`, 0.16639px, 이동 없음. 실패가 아니라 보정 생략.
`pan_elbow_validate02`에서 다른 자세를 만들었더니 `Different local geometry; candidate not validated here`로 종료. 기존 코드의 임의 passive 관절 ±2 제한 때문. 실제 자세 Pan −0.659, lift 22.593, Elbow −15.341. 물리적 모터 한계 아님.
`pan_elbow_validate_adaptive.py`는 국소 범위 경고만 기록하고 2° 이내 감독 시험 허용. `pan_elbow_validate03` 결과:

| 단계 | 값 |
|---|---|
| 시작 pose | [-0.65934,22.59341,-15.34066,87.60440,-14.19780,42.01065] |
| 시작 e | [0.392258,-42.322805] |
| 시작 norm | 42.324623 px |
| Pan 실제 +1.406593° | df=[1.040358,-6.859680], prediction error 0.798267px |
| Pan 이후 norm | 35.469047px, 16.1976% 감소 |
| 두 번째 Elbow 명령 | +2°, 실제 정착 후 +2.109890° |
| 오류 | `Nonselected joint moved` lift +0.351648° > 기존 .35° 기준 |
| 복구 촬영 후 norm | 33.557422px |
| 전체 감소율 | 20.714186% |
| Elbow 단계 추가 감소율 | 5.389558% |
| 실제 Elbow 단계 dq | [0,+0.351648,+2.109890,-0.175824,0,0] |
| joint drift | [0,0,0,0,0,0] |
| final goal error (present-goal) | [-0.527473,+0.791209,+0.175824,-0.175824,0,0] |

복구 촬영 경로 `jacobian_runs/pan_elbow_validate03/after02_recovered/sample.json`. `validation.json`은 Pan까지의 중간 결과일 수 있다. 실제 최종 복구 수치는 위 로그를 함께 보존한다. lift/wrist가 함께 움직였으므로 Elbow 독립 효과라고 주장 금지.

중요한 알고리즘 문제: 기존 adaptive는 Pan을 한 번만 허용해 두 번째 단계에서 Pan 방향 오차가 35px 남아도 Elbow +2°를 강제로 선택했음. Pan 방향을 제거한 독립 성분은 오히려 Elbow 음의 방향이 필요한 상태였다. 따라서 최신 통합 코드에서는 Pan 재사용을 허용하고 Elbow는 독립 성분이 양일 때만 사용하도록 수정했다.

## 7. 최신 통합 보정 로직 (실제 settle 소스 기준)

`rollout_pan_elbow_settle.py`가 현재 최신. `proposal()`:
- e = f_target - f_current, p=J Pan 열, b=J Elbow 열, u=p/||p||, v=(b-u(u·b))/||b-u(u·b)||.
- ep=u·e, ei=v·e, raw_pan=(p·e)/(p·p), raw_elbow=ei/||b-u(u·b)||.
- Pan: 최대 3회(옵션 1~3), |ep|>2px, step clip ±2°.
- Elbow: 최대 1회, ei>0.5px, raw_elbow≥0.5°, step +0.5~2°, 즉시 예측 전체 오차도 감소해야 사용. Pan 후보가 있으면 우선 Pan. Pan 예산 소진 시 독립 성분 조건을 충족하지 않는 Elbow는 사용하지 않음.
- 각 이동 전 GO 승인, motor limit margin 및 실제 경로 확인. 실제 이동량/영상 오차를 재촬영하여 감소 여부 검사. 오차가 증가하면 추가 명령 금지. 이전 측정 자세 차이는 `geometry_delta`로 기록만 함.
- `PASSIVE`는 Pan/wrist 등 4 encoder counts(0.351648°), lift 5 counts(0.43956°), gripper 0.35; 이전 lift 0.351648° 오류를 반영. 선정 관절은 최대 명령+0.5° 범위, 정착 4초/6샘플 검사. 이 수치는 검증된 충돌/안전 한계가 아니라 탐색적 계측 기준.
- 보정 완료 혹은 생략 후 운영자가 실제 파지 경로 확인하고 RESUME. `engine.reset()`, `interpolator.reset()`, `engine.resume()` 호출. `first_fresh_policy_goal`, `first_close_after_resume` 로그로 보정이 정책에 의해 상쇄되는지 확인. **실제 fresh chunk가 맞는지는 아직 장비에서 검증하지 않음.**
- 접근 중 기존 open gripper goal 유지. 자동 preclose 감지/숫자 기반 open 판정 제거, 수동 TAKE만. 원래 W8A8과 접근 조건이 달라졌으므로 대조군에도 같은 그리퍼 hold/TAKE 조건을 적용해야 공정한 비교 가능.

## 8. 통합 실행 실패 타임라인

1. `rollout_pan_integrated.py` / `rollout_pan_nohome.py`: 예전 HOME 관련 검사 제거. 초기 folded 자세에서 자동 preclose 오탐, 절대 gripper 30 임계값으로 중단. 이후 `rollout_pan_manual.py`로 수동 TAKE 전환. 이 파일들은 역사적 버전, 현재 사용하지 않는다.
2. `rollout_pan_elbow.py` 21:37경: 시작 pose `[0.65934,-103.29670,100.43956,73.80220,-14.10989,41.94407]`, open goal 41.944 유지, chunk 4216/4184/4537ms. TAKE 후 `Previous goal did not settle; no hold overwrite or new motion`, 보정 없음. 0.2Hz loop 경고 및 일부 JPEG 손상은 별도 문제. 자동 복귀 생략 정상.
3. `rollout_pan_elbow_handoff.py`: 실제 정지 여부와 goal residual 분리. stationary 12초 이내 관찰, old goal과 다르면 운영자 HOLD로 현재 raw encoder 값 한 번만 sync_write. 복구 `--take-at-start` 추가. 한 번 `FileExistsError: pan_runs/pan_elbow_integrated03`는 결과 폴더 중복으로 로봇 연결 전 종료. 시간 기반 새 폴더 사용.
4. 21:46경 최신 실제 장비 로그(실행 파일은 handoff 버전):
```
stationary_observed:
pose = [1.5384615,30.1538462,-32.6593407,78.7252747,-8.2197802,41.9440746]
goal = [1.8901099,29.1868132,-35.1208791,78.9010989,-8.5714286,41.9440746]
goal_error = [-0.351648,0.967033,2.461538,-0.175824,0.351648,0]
drift = [0,0,0,0,0,0]
current_hold_write:
raw_pose={shoulder_pan:2008,shoulder_lift:2247,elbow_flex:1633,wrist_flex:3098,wrist_roll:1954,gripper:2643}
old_goal={shoulder_pan:2012,shoulder_lift:2236,elbow_flex:1605,wrist_flex:3100,wrist_roll:1950,gripper:2643}
stopped: Pose changed while waiting; no new goal
run_end: correction_considered=true, policy_resumed=false
```
HOLD write 약 0.18초 후 종료. 이전 자세 고정 기준 4 ticks(0.352°)에 걸렸다는 코드상 설명. **실제 HOLD 후 변위 크기/관절별 값은 로그에 없으므로 정확한 물리적 원인은 미확정.** goal write가 성공적으로 기록된 것과 이후 안정화는 별개.

## 9. 최신 수정본 및 남아 있는 코드 문제

최신 `rollout_pan_elbow_settle.py`:
- `stationary()`는 목표 오차와 무관한 1.5초 관측(12초 timeout)으로 정지 판단.
- `handoff_hold()`는 현재 raw encoder와 min/max, 이전 목표를 확인하고 운영자 HOLD 후 한 번만 동기화. 목표 readback 확인. 반복 동기화 없음.
- `post_hold_settle()`는 HOLD 전 기준에 대해 첫 5개 8 ticks≈0.7033°, gripper 0.35의 제한된 transient envelope 내에서 최대 8초 관찰. 1.5초 안정 구간 및 `GOAL_TOL` 확인. 안정화된 새 자세 반환. `hold_transient_settled`, `hold_excursion_exceeded`, `hold_settle_timeout`, `hold_goal_changed` 기록.
- `GOAL_TOL=[.75,1.2,1.,.75,.5,.75]`, `STATIONARY_TOL=4*TICK+1e-8`.
- `--take-at-start`: 접근 정책을 실행하기 전에 TAKE 우선, 안전하게 파지 근처 정지 상태인 경우만. START→RECOVER→필요 시 HOLD→READY→GO(필요한 횟수)→RESUME. 접근 재실행 필요 없음.
- 12/23 이 인수인계 작성 중 실제 보관된 파일을 사용해 `python rollout_pan_elbow_settle.py --self-test` 실행, 두 PASS 문구 확인. 테스트 범위는 순수 계산 + fake bus의 handoff 및 TAKE 우선 분기. 실제 LeRobot/카메라/모터 전체 통합을 테스트한 것이 아님.

소스 리뷰상 다음에 확인할 잠재적인 문제(아직 재현된 오류로 단정 금지):
- `correction()`은 post_hold_settle 후에도 READY/GO/RESUME에서 `stable(...,anchor=q)`를 재호출한다. 새 정착 자세 기준이므로 HOLD 전 기준과는 다르지만 goal residual과 자세 변화 조건이 다시 걸릴 수 있다. 종료 이유/실제 변위/goal을 기록해 원인 구분. 또 숫자만 올리지 말 것.
- `track()`은 명령 후 모터가 움직였는데 작은 passive drift로 실패할 수 있다. 실패 후 이동을 무작정 반복하지 않고, 안전 정지 이후 읽기 전용 촬영과 goal readback으로 실제 결과 복구. 물리적 낙하/충돌 위험은 별도.
- `camera_adapter()`의 read_latest는 동일한 프레임을 반복 읽을 수 있음. frame sequence/timestamp 확인 가능 여부 검토. JPEG 오류와 stale frames를 확인하되 camera/quantization을 동시에 바꾸지 않는다.
- `wrap_tick()`은 original send_next_action 호출을 감싸고 Gate로 차단. `--take-at-start`에서는 original tick 이전 correction. RESUME에서 reset은 호출되지만 실제 inference API의 queue/interpolator/observation이 fresh인지 local LeRobot 소스로 확인. `first_fresh_policy_goal`이 새로운 pose/영상으로 생성된 chunk임을 로그로 검증. STOP/TAKE는 inference 호출을 즉시 중단하는 하드웨어 기능 아님.
- 이전 접근은 4~5.5초/chunk, 실제 loop 0.2Hz 경고. 30FPS target와 큰 차이; TAKE는 늦을 수 있어 접촉 직전보다 충분히 앞서 요청. 향후 접근/보정 시점 선택과 실제 속도 개선이 필요.
- 모델/참조 파일이 저장된 시점의 anchor와 현재 물리 장면이 다르면 경고만으로 해결되지 않음. 기준 파지 자세도 실제 성공 여부 미확정. 현재 접근에서 Elbow가 −32.66°로 측정 당시 −18~−16°와 차이가 큰 만큼 국소 J는 탐색 후보. 영상 오차 감소와 물리적 위치를 함께 보며, 실패 시 현재 접근 근처에서 필요한 관절만 1~2회 검증하거나 손끝 마커/측면 또는 wrist camera 기반 보정으로 전환 검토.

## 10. 내일 가장 먼저 할 일 — 명령 순서

실험 전 독립 비상정지, 팔 지지, 카메라/큐브 실제 위치, 접촉·부하·발열, 토크 상태 확인. 전날 마지막 자세/토크 상태가 그대로라는 가정 금지. 팀의 안전한 주차/기동 절차 준수. 이미 torque ON 및 안전 정지면 초기화 불필요. 다른 Python 제어 프로세스가 포트를 쓰지 않는지 확인. 현재 장비에서 기존 goal residual이 크다면 `arm_current_pose.py`도 실패할 수 있다. 자동 토크 cycling 또는 임의 재설정 금지.

### A. 오프라인 확인 (장비 연결 없음)
```bash
cd ~/vla-correction
pwd
git status --short
ls -l rollout_pan_elbow_settle.py jacobian_keyboard_session.py \
  jacobian_runs/elbow_positive01/positive_result.json \
  jacobian_runs/pan_elbow_target01/target/sample.json
python -m py_compile rollout_pan_elbow_settle.py
python rollout_pan_elbow_settle.py --self-test
python rollout_pan_elbow_settle.py --preflight
```
`--preflight`는 모델/참조 파일 구조, API, 설치된 vision patch, quant paths 등을 확인하지만 하드웨어/추론 성공을 증명하지 않는다. `fixed_scene_confirmed` 검사에 실패하면 로컬 keyboard08 패치본인지 확인. **초기 배포본을 덮어쓰지 말고 전날 실제 사용한 파일을 Git으로 복원.**

### B. 이미 파지 근처 안전 자세인 경우 (추천, 조건 충족할 때만)
```bash
cd ~/vla-correction
RUN="pan_runs/pan_elbow_integrated_$(date +%Y%m%d_%H%M%S)"
echo "$RUN"
python rollout_pan_elbow_settle.py --root "$RUN" \
  --threads 4 --duration 240 --take-at-start
```
START → RECOVER → HOLD(요청하는 경우만, 움직이지 않고 하중/접촉 이상 없는 경우) → READY → 필요할 때 GO → 실제 파지 경로 적절할 때만 RESUME. 각 prompt가 실제로 뜰 때 입력; 무조건 전부 입력하는 것은 아님. 현재 위치가 파지 근처가 아니면 이 모드 사용 금지. 별도 TAKE 불필요.

### C. W8A8 접근부터 필요한 경우
터미널 1:
```bash
cd ~/vla-correction
RUN="pan_runs/pan_elbow_integrated_$(date +%Y%m%d_%H%M%S)"
printf '%s\n' "$RUN" > /tmp/vla_pan_elbow_run_path
echo "$RUN"
python rollout_pan_elbow_settle.py --root "$RUN" --threads 4 --duration 240
```
START → APPROACH. 큐브에 닿기 충분히 전에 터미널 2:
```bash
cd ~/vla-correction
RUN=$(cat /tmp/vla_pan_elbow_run_path)
test -d "$RUN" && touch "$RUN/TAKE"
```
실험 중 안전 문제/종료 필요시 소프트웨어 STOP:
```bash
cd ~/vla-correction
RUN=$(cat /tmp/vla_pan_elbow_run_path)
test -d "$RUN" && touch "$RUN/STOP"
```
물리적 비상정지는 실험실 절차에 따라 별도 사용. STOP은 기존 목표값 및 토크를 해제하지 않으며 blocking input/inference가 끝나기 전 즉시 처리되지 않을 수 있음.

### D. 결과 확인
터미널 1에서 RUN 변수가 유지되거나 실제 출력 경로를 직접 대입:
```bash
ls -lah "$RUN"
tail -n 30 "$RUN/trace.jsonl"
if test -f "$RUN/correction.json"; then cat "$RUN/correction.json"; fi
if test -f "$RUN/latency.csv"; then cat "$RUN/latency.csv"; fi
```
실험 중 우선 성공해야 하는 이벤트: `handoff_settled` → `proposal` → `command_issued`(필요한 경우) → `correction_result` → `fresh_policy_resume` → `first_fresh_policy_goal`. `correction_considered=true`는 보정 성공 의미가 아니다. 실제 motion이 있었는지 `moves`/`actual_joint_delta` 확인. 영상 오차가 작아 skip한 것은 오류가 아니다.

## 11. 실패 시 대응표 (내일 GPT가 우선 사용할 의사결정)

| 현상 | 확인/대응 |
|---|---|
| `FileExistsError` | 새 timestamp root. 기존 결과 삭제 금지. |
| `Previous goal did not settle` | 어떤 stable 호출인지 trace/stack 확인. 현재 pose-goal, drift, torque/mode 기록. 기존 목표 도달 여부와 실제 정지 분리하되 움직이는 팔에 HOLD 금지. |
| `hold_excursion_exceeded` | 해당 delta/peak/goal_error 저장. 추가 이동 금지. 이전 8-tick 범위를 계속 늘리지 않음. 실제 하중/기계적 저항 및 goal sync 영향 확인. |
| `hold_settle_timeout` | 시간별 pose/goal/drift 및 읽기 가능한 모터 load/current/temperature/status 확인. 안정화 안 된 팔에서 계속 진행 금지. |
| `Pose changed while waiting` | HOLD 전/후 또는 READY/GO/RESUME 중 어디인지 구분. 사용자 승인 중 실제 자세 변한 경우 새 preview 필요. |
| `Nonselected motion exceeds count-aware bound` | 변위 방향/관절/크기 확인. 실제 정지 후 읽기 전용 복구 촬영; 무조건 재시험 금지. |
| `CUBE OCCLUDED` | 동일 장면이 실제 확인됐고 마커 검출 유효하면 anchor 사용. 실제 큐브/카메라 이동이면 재참조. |
| `No measured improvement` | J 예측 vs 실제 df/dq 확인. 오차 증가인데 반복 명령 금지. 필요하면 현재 접근 자세 국소 측정 또는 wrist/손끝 기준 대안. |
| Pan만 움직이고 Elbow 생략 | 독립 오차 방향 제약 때문일 수 있음. 정상. Elbow +를 억지 적용하지 말 것. |
| RESUME 후 보정 무너짐 | first_fresh_policy_goal/first_close_after_resume 및 새 chunk 확인. 직접 제어/정책 혼합 방법 재검토; 오래된 action chunk 재사용 금지. |
| 실제 큐브 찌름/높이 불일치 | top camera 영상 오차만으로 해결 판단 금지. STOP. wrist/측면 관측, 실제 파지 reference 확보 또는 보정축/특징 재설계. |

권장 다음 구조적 개선: HOLD 실패가 반복되면 현재 위치 동기화가 모터 holding effort를 바꿔 움직이는지 계측하고, 안전한 접근 구간에서 정책이 정착하기 충분한 시간을 마련하는 handoff 설계로 변경. 필요하면 safe pregrasp 단계에서 정책 제어를 먼저 마무리한 뒤 별도 로컬 보정. goal sync를 반복하거나 움직이는 상태에서 덮어쓰는 방식 금지. 레지스터 이름은 실제 설치된 driver table로 확인. 과거 모터 진단 코드는 제안만 되었고 실행 결과는 없음.

## 12. 파일 목록 및 보존 우선순위

| 파일 | 용도/상태 |
|---|---|
| `rollout_pan_elbow_settle.py` | **최신 통합 실행**, 실제 미검증, self-test PASS |
| `rollout_pan_elbow_handoff.py` | 이전 handoff 수정판, 실제 HOLD 직후 실패 기록 |
| `rollout_pan_elbow.py` | 초기 2축 통합, 실제 이전 목표 정착 실패 |
| `rollout_pan_manual.py`, `rollout_pan_nohome.py`, `rollout_pan_integrated.py` | 이전 Pan 통합 역사적 버전; 내일 실행 대상 아님 |
| `pan_elbow_validate_adaptive.py` | 국소 범위 경고만 남긴 독립 검증, 20.71% 복구 결과 |
| `pan_elbow_validate.py` | 초기 독립 검증 / target 저장 |
| `elbow_positive.py` | 단방향 2축 후보 측정 성공 |
| `elbow_pilot.py`, `elbow_resume.py` | 양방향 실패 기록 / 재개 시도, 다시 실행 불필요 |
| `pan_validate_once.py` | 독립 Pan 검증 67.49% |
| `jacobian_keyboard_session.py` | **현재 PC의 실제 수정된 keyboard08 필수**, 초기 배포본으로 교체 금지 |
| `jacobian_independent.py` | 실제 수정된 pair/feature/fit helper 필수 |
| `fix_jacobian_vision.py`, `fix_jacobian_occlusion.py` | 기존 코드용 패치 역사; 이미 적용된 파일에 재적용 금지 |
| `topcam_detect.py` | 마커 HSV 검출 |
| `arm_current_pose.py` | lab-approved 현재 자세 유지 기동 보조; 필요할 때만 |
| `rollout_quant.py`, `quant_compat.py`, `quantize_smolvla.py` | 기존 W8A8 로딩/호환/양자화 코드; 현재 로컬 버전 보존 |
| `jacobian_runs/elbow_positive01/positive_result.json` | **실행 필수 J 모델** |
| `jacobian_runs/pan_elbow_target01/target/sample.json` | **실행 필수 참조** |
| `jacobian_runs/keyboard08`, `pan_target01`, `pan_validate01`, `elbow01`, `elbow02`, `pan_elbow_validate01~03` | 실측 로그/샘플, 작은 JSON/CSV 우선 보존 |
| `pan_runs/pan_elbow_integrated*` | 통합 실행 `trace.jsonl`, `latency.csv`, `correction.json`(존재 시), start/before/after images |
| v25/v26, home_pose, home_route | 이전 연구 기록으로만 분류, 최신 실행 경로 아님. HOME 복구/등록 금지. |

특히 ChatGPT에 보관된 초기 `jacobian_keyboard_session.py`는 설치된 keyboard08 버전과 다르다(초기 snapshot 15프레임, fixed_scene_confirmed 없음). `jacobian_independent.py`도 patch 적용 전 버전일 수 있음. 내일 Git에는 **WSL의 실제 실행 파일**을 올려야 한다. 이 문서 작성 환경에는 WSL 프로젝트 전체와 실제 실험 JSON/사진은 없으며 로그에서 수치를 정리한 것. 필수 JSON을 수치만 보고 임의로 재생성하지 말 것(참조 feature 등 빠진 데이터가 있음).

## 13. 연구 결과 보고 기준 및 후속 실험

- 현재 확인된 것은 정적인 국소 이미지 피드백과 통합 접근/handoff 시도. W8A8 개선 성공률, 자동 보정 성공, 실제 파지 성공은 아직 주장 불가.
- 다음 1회는 감독하 통합 성공 여부 검증: TAKE, HOLD 필요 여부, 영상 보정, RESUME, 파지/들기, 보정 상쇄 여부 로그.
- 이후 같은 시작 분포/큐브 위치/카메라/그리퍼 접근 방식/TAKE 조건/timeout으로 baseline W8A8와 W8A8+correction 비교. 보정하지 않는 대조군에도 동일한 감독/hold/재추론 절차 적용해야 보정 효과 분리 가능. 원래 정책 그대로의 W8A8는 별도의 비교군으로 분리.
- 매 trial에 success(실제 큐브 들기/유지, 사전 정의), 실패 이유, 접근/보정 시간, 추론 latency, 보정 전후 이미지 오차, 실제 dq, 사람 개입 횟수 기록. 샘플 수와 조건을 명시하고 성공률 과장 금지. FP 비교가 필요하면 같은 CPU/float32/동일 절차로 비교.
- 실제 파지 reference가 부정확하면 성공한 파지 직전 frame/pose를 새 참조로 확보하고 동일 anchor 및 고정 장면 확인. 이미지 2D 기준이 실패하면 3D/측면/손끝 특징으로 변경.

**새 GPT의 첫 응답은 위 내용을 반복 요약하는 것보다 최신 소스/필수 파일 및 현재 장비 상태 확인 → 최신 settle 파일 실행 계획 → 실패 로그에 맞춘 한 가지 구체적인 조치여야 한다. HOME 및 반복 캘리브레이션으로 되돌아가지 말 것.**
