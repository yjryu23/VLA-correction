class WristTrigger:

    def __init__(self):
        self.count = 0
        self.direction = 0
        self.triggered = False

    def update(self, record):

        if self.triggered:
            return False

        error = record.get("error")
        ratio = record.get("area_ratio")
        gripper = record.get("gripper_current")
        margin = record.get("margin")

        if (
            error is None
            or ratio is None
            or gripper is None
            or margin is None
            or gripper < 30
            or not 0.30 <= ratio <= 0.45
            or margin < 20
        ):
            self.count = 0
            self.direction = 0
            return False

        ex = error[0]

        if abs(ex) < 20:
            self.count = 0
            self.direction = 0
            return False

        direction = 1 if ex > 0 else -1

        if direction == self.direction:
            self.count += 1
        else:
            self.direction = direction
            self.count = 1

        if self.count >= 2:
            self.triggered = True
            return True

        return False
