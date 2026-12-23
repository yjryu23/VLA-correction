class WristTrigger:

    def __init__(self):
        self.previous = None
        self.triggered = False

    def update(self, record):

        if self.triggered:
            return False

        e = record.get("error")
        ratio = record.get("area_ratio")
        grip = record.get("gripper_current")
        margin = record.get("margin")

        valid = (
            e is not None
            and ratio is not None
            and grip is not None
            and margin is not None
            and grip >= 30
            and margin >= 20
            and 0.33 <= ratio <= 0.60
            and -10 <= e[1] <= 30
            and abs(e[0]) >= 20
        )

        if not valid:
            self.previous = None
            return False

        x = float(e[0])
        prev = self.previous
        self.previous = x

        if prev is None:
            return False

        same_direction = x * prev > 0
        worsening = abs(x) - abs(prev) >= 2

        if same_direction and worsening:
            self.triggered = True
            return True

        return False
