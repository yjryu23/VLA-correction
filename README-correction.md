# VLA visual correction — 장비 연결 전 준비 패키지

SO-101 / SmolVLA / LeRobot 연구의 `fixed_20k` 기반 `w8a8_uniform` 양자화 모델에서 물체 파지 직전의 XY 접근 오차를 줄이기 위한 독립 모듈입니다. 실제 로봇을 제어하는 코드는 포함하지 않았습니다. 모든 제공 실행 예제의 관절 이동은 소프트웨어 모의 이동뿐입니다.

## 1. 기존 저장소에 추가할 파일

압축을 풀고 **기존 저장소의 루트**에 `correction/`, `tests/test_correction.py`, `measurement_templates/`, `requirements-correction.txt`, `README-correction.md`를 복사합니다. 기존 동일 이름 파일이 있으면 먼저 내용을 비교하고 덮어쓰지 않습니다. 새 git 저장소로 초기화할 필요가 없습니다.

- `correction/camera.py`: OpenCV BGR 프레임, 이미지 읽기, 카메라 자원 해제
- `correction/detection.py`: HSV 색상 분할 + contour 중심 검출, 잘림/복수 후보 차단
- `correction/calibration.py`: 실측 대응점에서 평면 Homography 계산, 픽셀 → mm
- `correction/jacobian.py`: 관절 변화량(deg)과 XY 변위(mm)의 지역 선형 관계 추정, 댐핑 의사역행렬 보정
- `correction/controller.py`: 보정량 제안, 반복/실패/누적 이동/비개선 중단 로직
- `correction/demo.py`: 실제 하드웨어 없이 검출→변환→보정 순환 테스트
- `correction/inspect_frame.py`: 사진 또는 실제 카메라 프레임 한 장을 검출해 PNG로 저장
- `correction/fit_measurements.py`: 실측 CSV의 변환 행렬/Jacobian 오프라인 추정
- `measurement_templates/`: 실제 측정과 평가에 사용할 빈 CSV 양식

## 2. Windows PowerShell (기존 .venv 사용)

VS Code에서 기존 VLA-correction 폴더를 열고 터미널을 실행합니다.

```powershell
git status --short --branch
git remote -v
git branch --show-current
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip list
```

이미 OpenCV와 NumPy가 있다면 설치를 건너뛸 수 있습니다. OpenCV GUI 버전과 headless 버전을 한 환경에 중복 설치하지 않습니다. 설치가 필요하면 아래처럼 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-correction.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m correction.demo --color red
.\.venv\Scripts\python.exe -m correction.inspect_frame --image correction_outputs/sample.png --color red
```

PowerShell 스크립트 실행 정책이 Activate.ps1을 막더라도 가상환경의 Python을 직접 실행하면 됩니다. WSL을 사용한다면 별도의 Linux 가상환경을 만들어 `python`으로 실행하세요. Windows의 .venv는 Linux에서 재사용하지 않습니다.

성공 시 `correction_outputs/`에 sample.png, before.png, after.png, inspection.png, correction_log.csv가 생깁니다. 색상을 바꾸거나 반복 실행하면 동일 경로가 덮어써지므로 `--output correction_outputs/yellow` 같은 새 경로를 사용하세요.

다른 팀원의 실제 사진으로 테스트할 때:
```powershell
.\.venv\Scripts\python.exe -m correction.inspect_frame --image "path/to/photo.png" --color green
```
사진은 BGR로 읽어 들입니다. HSV 기본 범위와 contour 크기는 실촬영 환경에서 조정할 초기값입니다. 영상 내 목표 색이 여러 개면 판별하지 않고 정지하는 방식을 택했습니다. 파지점과 마커는 서로 다를 수 있습니다. 모의 테스트는 20 mm 마커 오프셋을 사용하지만 실제 값이 아니며, 마커 높이 및 회전으로 오프셋이 변하면 실제 설정에서 재측정해야 합니다.

## 3. 장비 연결 후 꼭 측정할 것

### 카메라와 평면 좌표계

1. Top-down 카메라 고정, 실제 해상도와 촬영 영역 기록. 실제 사용 시 기존 rollout 카메라 프레임을 재사용하는 것이 바람직합니다. 두 프로세스가 같은 장치를 중복 점유하지 않도록 합니다.
2. 같은 XY 기준 평면에서 충분히 분산된 대응점 >=4개 측정; 가능하면 더 많이 측정하고 독립 검증점을 별도로 기록. 왜곡이 크면 먼저 내부 파라미터를 구해 왜곡 보정합니다.
3. 마커와 대상이 서로 다른 높이에 있을 경우 시차 때문에 같은 homography를 그대로 적용하면 오류가 발생할 수 있습니다. 실제 사전 파지 높이 및 카메라 방향에서 측정 검증하고 필요하다면 별도의 변환 또는 3D 모델을 사용합니다.
4. 목표 물체 색 및 별도 마커의 색을 검출합니다. 마커에서 실제 파지점까지의 XY 오프셋을 실제 사전 파지 자세에서 기록합니다.
5. `measurement_templates/calibration.csv`의 사본에 데이터를 채워 추정합니다. 아래는 파일명 예시입니다.

```powershell
.\.venv\Scripts\python.exe -m correction.fit_measurements calibration --csv measurements/calibration.csv --validation-csv measurements/calibration_validation.csv --output measurements/calibration.json
```

### 실측 Jacobian

좌/중/우 영역 및 동일한 pre-grasp 높이와 방향의 자세마다, 원래 자세로 돌아와 선택된 관절을 한 개씩 독립적으로 미세 변화시키고 **실제 측정 관절각 변화량**과 손끝 XY 변위를 기록합니다. 단위는 deg, mm입니다. 어떤 관절을 선택하는지는 SO-101의 실제 자세·제어 인터페이스 확인 후 결정합니다. CSV의 joint1, joint2는 예시 이름이며 실제 joint name을 저장해야 합니다. 관절 3개 이상 사용 시 동일 패턴의 열을 추가할 수 있습니다. 회전과 높이 움직임도 별도로 측정·제한해야 합니다. 실제 로봇을 움직이기 전 작업 공간, 충돌과 관절 한계, 정지 방법을 현장에서 검증합니다.

```powershell
.\.venv\Scripts\python.exe -m correction.fit_measurements jacobian --csv measurements/jacobian_left.csv --output measurements/jacobian_left.json
```

중앙과 오른쪽도 별도 CSV와 JSON으로 관리합니다. 추정 잔차와 조건수를 보고 데이터 품질을 평가하되, 작은 잔차만으로 로봇 제어 가능 여부를 확정하지 않습니다.

## 4. 기존 모델 연동 (팀원과 확인해야 할 사항)

연결해야 할 기존 롤아웃 코드: 예를 들어 rollout_quant.py, eval_trials.py. 실제 저장소 코드는 제공받지 못했으므로 이 패키지에서는 임의의 LeRobot API로 제어하지 않습니다. 팀원과 다음 인터페이스를 확정합니다.

- 같은 top 프레임 공급: 기존 observation에 top/camera1 중 어느 키인지, BGR/RGB, torch tensor/NumPy, 정규화, 해상도, 시간 정보 확인.
- 관절 상태 및 action: 키 이름/순서, 도/라디안/정규화, 절대 위치 vs 변화량, 움직임 완료 확인, 로봇 명령 소유권.
- correction 시작 조건: 사전 파지 단계 식별 + 그리퍼 열림 확인 + 높이/접근 자세 확인 + 목표 색상에 대한 확실한 검출. 단순히 낮은 검출 오차만으로 물체를 집지 않습니다.
- 양자화 모델 일시 정지: 기존 action chunk/queue가 보정 명령을 덮어쓰지 않도록 비우고 보정 중 단일 명령 공급자만 허용.
- live adapter: 별도 실장 검증 후, 새 프레임/안정된 관절 피드백으로 observe()를 제공하고 실제 제어 API에 맞춰 apply_delta()를 구현. 작업공간, 높이, 방향, 관절·속도·누적·시간 한계, 이상 시 정지/비상정지와 사람 접근 금지 등의 실장 검증 필수.
- 보정 성공: 기존 계획에 따라 재관측 후 안전한 파지/후속 행동으로 이어가기. 실패 시 무리하게 파지·전달하지 않고 안전하게 중단하고 실패 기록.
- 보정 값은 모델의 weight나 activation을 바꾸는 것이 아니라 실행 단계의 로컬 보정입니다.

현재 Settings 값, 시뮬레이션 J, 마커 오프셋 및 scale은 모두 예시이며 실물 동작에 그대로 사용하면 안 됩니다.

## 5. 실험 기록

trial_log.csv 사본에 모델(FP32/W8A8 등), Pick/Give, 색(red/yellow/green), 시작 위치(left/center/right), correction ON/OFF, 초기/최종 오차, 반복 및 성공 여부, 소요시간을 남깁니다. 기존 팀의 평가지표와 무작위화된 반복 조건을 동일하게 유지합니다. 폐루프 보정 수렴과 최종 task 성공은 별개로 기록합니다. mock 결과는 실험 성능으로 보고하지 않습니다.

## 6. GitHub에 공유 (기존 브랜치 유지)

```powershell
git status --short --branch
git remote -v
git branch --show-current
```

이미 `feature/visual-correction`이면 그대로 계속합니다. 다른 브랜치에서 작업 중이며 기존 변경사항이 있으면 먼저 확인 및 저장합니다. 브랜치가 존재할 경우 `git switch feature/visual-correction`, 없는 경우 (기존 올바른 기준 커밋에서) `git switch -c feature/visual-correction`.

.gitignore 기존 내용에 아래를 추가하되 팀 정책을 우선합니다:
```
.venv/
__pycache__/
*.pyc
correction_outputs/
measurements/
.env
```

```powershell
git add correction/ tests/test_correction.py measurement_templates/ requirements-correction.txt README-correction.md .gitignore
git diff --cached --stat
git diff --cached
git commit -m "Add offline visual correction pipeline and tests"
git push -u origin feature/visual-correction
git status
```
원격이 origin인지 먼저 확인하세요. 이미 같은 이름의 브랜치가 remote에 있으면 fetch 후 기존 원격 브랜치를 확인해서 변경 사항을 보존합니다. push가 거부되면 force push하지 말고 원인을 확인합니다. GitHub에서 브랜치와 커밋이 보이는지 확인하고 팀원에게 브랜치 이름과 실행 명령을 전달. main 직접 수정/병합하지 않습니다.
