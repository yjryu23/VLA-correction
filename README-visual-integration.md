# VLA 시각 보정 연동 준비 (shadow 모드)

기존 `VLA_correction_starter` 위에 추가하는 파일입니다. 실제 로봇 위치를 바꾸는 보정은 아직 활성화되지 않았습니다.

## 적용 / 실행
- 기존 VLA-correction 루트에 압축을 풀어 기존 `correction/` 폴더에는 두 모듈을 추가하고, `tests/`에는 새 테스트를 추가합니다.
- 기존 양자화 모델, `quantize_smolvla.py`, `rollout_quant.py`, `eval_trials.py`, LeRobot 소스는 그대로 둡니다.
- Windows와 WSL의 실제 프로젝트 경로는 로컬 Desktop(OneDrive가 아닌 곳)입니다.
- 추가 라이브러리 설치 불필요 (기존 cv2와 numpy 사용).

WSL에서:
```bash
source ~/.venvs/vla-model/bin/activate
cd "/mnt/c/Users/lovel/Desktop/VLA correction folder/VLA-correction"
python -m unittest discover -s tests -v
python -m py_compile correction/visual_strategy.py rollout_quant_visual.py eval_trials_visual.py
python eval_trials_visual.py plan
```

등록 호환성 테스트는 사용자 WSL에서만 최종 확인할 수 있습니다. 아래 명령은 클래스 등록만 수행하며 로봇에 연결하지 않습니다.
```bash
python -c "from correction.visual_strategy import VisualObserverStrategyConfig; print(VisualObserverStrategyConfig)"
```

장비 없는 명령 구성 테스트(아래 CAMS 값 '{}'는 **dry-run 전용**):
```bash
python eval_trials_visual.py run --label dry_baseline --recipe w8a8_uniform --ckpt fp32/pretrained_model --cams '{}' --dry-run
python eval_trials_visual.py run --label dry_shadow --recipe w8a8_uniform --ckpt fp32/pretrained_model --cams '{}' --visual-mode shadow --camera-key top --camera-order RGB --dry-run
```
top/RGB는 예시이며 실제 raw observation key와 카메라의 색 순서를 실측/설정에서 확인해야 합니다.
실제 장비 실행은 명시적인 --allow-hardware-rollout 옵션 없이는 시작되지 않습니다. 연결 및 안전 검증 전에는 항상 dry-run을 사용하세요.

## 설계
- `correction/integration.py`: raw observation의 NumPy HWC uint8 프레임을 RGB/BGR 설정에 따라 변환, HSV 검출, 픽셀 중심 좌표와 raw 관절 위치 기록.
- `correction/visual_strategy.py`: 실제 첨부된 BaseStrategy의 관측 처리 메서드만 확장합니다. 원래의 run()/send_next_action()/teardown() 제어 경로는 유지하고 새로운 모터 명령을 만들지 않습니다. 기본 0.25초 간격으로 기록합니다. 관측 로깅은 기존 제어 루프에 연산 부하를 추가할 수 있습니다.
- `rollout_quant_visual.py`: 기존 rollout_quant.main() 호출, 체크포인트에서 __main__으로 저장된 클래스 이름 두 개 노출, shadow 전략 등록.
- `eval_trials_visual.py`: 기존 평가 파일을 별도 사본으로 유지. 단일 시험 18회와 연속 시험 3회 계획 보존. color를 명시적으로 전달. baseline과 shadow 모드만 지원하며 active correction은 없음. shadow는 sync 방식만 허용. 결과는 기본적으로 correction_outputs/visual_eval 아래 별도 보관. 기존 shadow CSV 덮어쓰기 금지.
- `tests/test_visual_integration.py`: 기존 가상 장면 기반 7개 테스트.

## Shadow 기록의 의미
CSV의 marker_error_*_px 값은 목표 중심 - 파란 마커 중심입니다. 실제 파지점 오차(mm)가 아닙니다. raw 관절 .pos 값의 단위는 아직 확정하지 않았습니다.
관측 샘플 시간은 카메라의 실제 노출 시간이 아니라 wrapper에서 기록한 관측 호출 시간 경계입니다.
검출 실패·모호성·카메라 키 불일치가 로그에 기록됩니다.
한 번이라도 기록 실패 시 shadow가 비활성화되며 기존 baseline 동작은 유지되므로 해당 trial의 기록은 불완전합니다.

## 실제 보정은 현장 검증 후 별도 구현
1. raw 카메라 키, dtype/shape, 색 순서 및 프레임 신선도 확인.
2. 실측 homography, marker-to-grasp offset, 위치별 Jacobian 및 단위 검증.
3. pregrasp 자세/그리퍼 열린 상태/작업 공간/다른 사람이 접근하지 않는 상태를 확인하는 trigger 설계.
4. inference pause의 실제 계약, 이전 action queue 및 interpolator 무효화, 안전한 정지 및 새 관측으로 재계획 방법 확인.
5. 기존 safety processor와 dispatch 권한을 우회하여 wrapper.inner 또는 send_action에 직접 임의 보정량을 보내지 않음.
6. 실제 로봇에서 보정 명령이 안전하게 실행되고 결과가 확인되기 전 active mode를 추가하지 않음.

이 패키지는 실제 LeRobot 설치 환경에서의 import 등록 및 하드웨어 움직임을 이 작업 환경에서 검증한 것은 아닙니다.
