"""The complete parameter set, its CLI-style names and integer encodings."""
import json
import math
from dataclasses import asdict, dataclass, fields, replace

G = 9.80665
# (direction, magnitude). Direction: 0 none, 1 accelerometer flow angles, 2 inertial pulled to those,
# 3 inertial pulled to zero, 4 pure inertial. Magnitude: 0 BASIC, 1 BASIC with gravity along the estimated
# motion, 2 the same blended with inertial acceleration.
VARIANTS = {"D0M0": (0, 0), "D1M0": (1, 0), "D1M1": (1, 1), "D1M2": (1, 2), "D2M0": (2, 0), "D2M1": (2, 1),
            "V1": (4, 0), "V2": (3, 0)}

# field: (CLI name, CLI units per unit, min, max, True if the setting does not exist in Betaflight yet)
CLI = {
    "gravity": ("tpa_speed_basic_gravity", 100, 1, 65535, False),
    "delay": ("tpa_speed_basic_delay", 1000, 1, 65535, False),
    "pitch_offset": ("tpa_speed_pitch_offset", 10, -32768, 32767, False),
    "k_lift": ("tpa_speed_3d_lift", 1000, 1, 65535, True),
    "alpha0": ("tpa_speed_3d_zero_lift_aoa", 10, -450, 450, True),
}
SIDE_RATIO = 10.0   # k_lift / k_side, shared by all aircraft


@dataclass(frozen=True)
class Params:
    # per aircraft, the existing BASIC settings
    gravity: float = 0.5        # sqrt(1 / thrust-to-weight)
    delay: float = 1.0          # s
    pitch_offset: float = 0.0   # deg, magnitude M0 only
    # per aircraft, new
    k_lift: float = 0.4         # 1/m, CL_alpha * rho * S / (2 m)
    alpha0: float = 0.0         # deg, body angle of attack at which the wing makes no lift
    # shared constants
    k_side: float | None = None # 1/m, the same for side force; None is k_lift / SIDE_RATIO
    tau_x: float = 1.0          # s, inertial forward blend, studied variants only
    tau_y: float = 0.1          # s
    tau_z: float = 0.1
    variant: str = "D1M1"

    @property
    def side(self):
        return self.k_lift / SIDE_RATIO if self.k_side is None else self.k_side

    @property
    def twr(self):
        return 1.0 / self.gravity ** 2

    @property
    def drag_mass_ratio(self):
        return 1.0 / ((2.0 / math.log(3.0)) ** 2 * self.twr * G * self.delay ** 2)

    def with_tau(self, tau):
        return replace(self, tau_x=tau, tau_y=tau, tau_z=tau)

    def to_cli(self):
        """{CLI name: integer}, clamped to the setting's range."""
        return {name: int(min(hi, max(lo, round(getattr(self, f) * scale))))
                for f, (name, scale, lo, hi, _) in CLI.items()}

    @classmethod
    def from_cli(cls, values, variant="D1M1", **shared):
        return cls(variant=variant, **shared, **{f: values[name] / scale
                                       for f, (name, scale, *_) in CLI.items() if name in values})

    def rounded(self):
        """The values the flight controller would really use after copying the CLI text."""
        return replace(self, **{f: getattr(Params.from_cli(self.to_cli()), f) for f in CLI})

    def used_fields(self):
        direction, magnitude = VARIANTS[self.variant]
        used = ["gravity", "delay"]
        if magnitude == 0:
            used += ["pitch_offset"]
        if direction in (1, 2):
            used += ["k_lift", "alpha0"]
        return used

    def cli_text(self):
        values, used = self.to_cli(), self.used_fields()
        old = [f"set {CLI[f][0]} = {values[CLI[f][0]]}" for f in used if not CLI[f][4]]
        new = [f"# set {CLI[f][0]} = {values[CLI[f][0]]}" for f in used if CLI[f][4]]
        text = ["# existing Betaflight settings"] + (["set tpa_speed_type = BASIC"] if not new else []) + old
        if new:
            text += ["", "# PROPOSED new settings, not in any firmware yet", *new]
        return "\n".join(text) + "\n"

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, d):
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


def load_params(path):
    """(3D params, BASIC params) of a fit's params.json."""
    with open(path) as f:
        d = json.load(f)
    return Params.from_json(d["params"]), Params.from_json(d["basic"])
