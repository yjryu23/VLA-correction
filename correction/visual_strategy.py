"""External LeRobot strategy: original autonomous motion + read-only pixel logging.

The baseline BaseStrategy owns every motor tick. This subclass never replaces,
pauses or adds an action; it adds a sampled observer of obs_raw only.
"""
from dataclasses import dataclass
import logging

from lerobot.rollout.configs import RolloutStrategyConfig
from lerobot.rollout.strategies.base import BaseStrategy

from .integration import ShadowObserver, ShadowSettings

logger = logging.getLogger(__name__)


@RolloutStrategyConfig.register_subclass("visual_observer")
@dataclass
class VisualObserverStrategyConfig(RolloutStrategyConfig):
    target_color: str = ""
    camera_key: str = ""
    color_order: str = ""
    sample_interval_s: float = 0.25
    shadow_log: str = ""


class VisualObserverStrategy(BaseStrategy):
    def __init__(self, config: VisualObserverStrategyConfig):
        super().__init__(config)
        self._shadow = None
        self._shadow_robot = None
        self._reported_statuses = set()

    def setup(self, ctx):
        cfg = self.config
        if not cfg.shadow_log:
            raise ValueError("A unique --strategy.shadow_log path is required")
        settings = ShadowSettings(cfg.target_color, cfg.camera_key,
                                  cfg.color_order, cfg.sample_interval_s)
        observer = ShadowObserver(settings, cfg.shadow_log)
        try:
            self._shadow = observer
            self._shadow_robot = ctx.hardware.robot_wrapper
            super().setup(ctx)
        except BaseException:
            observer.close()
            self._shadow = None
            raise
        logger.info("[visual-shadow] Read-only observation logging: %s", cfg.shadow_log)

    def _process_observation_and_notify(self, processors, obs_raw):
        # Preserve the exact baseline path and return value.
        processed = super()._process_observation_and_notify(processors, obs_raw)
        if self._shadow is not None:
            try:
                row = self._shadow.sample(obs_raw, observed_at=self._shadow_robot.observation_time)
                if row and row["status"] not in self._reported_statuses:
                    self._reported_statuses.add(row["status"])
                    logger.info("[visual-shadow] %s", row["status"])
            except Exception:
                # Diagnostic failures must not introduce new motor commands.
                logger.exception("[visual-shadow] Logging disabled after error; trial log is incomplete")
                self._shadow.close()
                self._shadow = None
        return processed

    def teardown(self, ctx):
        try:
            super().teardown(ctx)
        finally:
            if self._shadow is not None:
                self._shadow.close()
                self._shadow = None
