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

# field: (CLI units per unit, min, max)
ENCODING = {"gravity": (100, 1, 65535), "delay": (1000, 1, 65535), "pitch_offset": (10, -32768, 32767),
            "alpha0": (10, -450, 450), "k_lift": (1000, 1, 65535)}
# tpa_speed_type: {CLI name: field}. tpa_speed_pitch_offset is shared by the two types and means something else
# in each: the fitted 1D pitch offset in BASIC, the zero-lift angle of attack in BASIC_3D.
SETTINGS = {
    "BASIC": {"tpa_speed_basic_delay": "delay", "tpa_speed_basic_gravity": "gravity",
              "tpa_speed_pitch_offset": "pitch_offset"},
    "BASIC_3D": {"tpa_speed_basic_delay": "delay", "tpa_speed_basic_gravity": "gravity",
                 "tpa_speed_pitch_offset": "alpha0", "tpa_speed_basic_lift": "k_lift"},
}
SIDE_RATIO = 10.0   # k_lift / k_side, shared by all aircraft


def _encode(field, value):
    scale, lo, hi = ENCODING[field]
    return int(min(hi, max(lo, round(value * scale))))


@dataclass(frozen=True)
class Params:
    # per aircraft
    gravity: float = 0.5        # sqrt(1 / thrust-to-weight)
    delay: float = 1.0          # s
    pitch_offset: float = 0.0   # deg, BASIC only (magnitude M0): tpa_speed_pitch_offset of the BASIC type
    k_lift: float = 0.4         # 1/m, CL_alpha * rho * S / (2 m)
    alpha0: float = 0.0         # deg, body angle of attack at which the wing makes no lift, positive with the air
                                # from below the nose: tpa_speed_pitch_offset of the BASIC_3D type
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

    @property
    def speed_type(self):
        """The tpa_speed_type these parameters are exported as."""
        return "BASIC_3D" if VARIANTS[self.variant][0] in (1, 2) else "BASIC"

    def to_cli(self):
        """{CLI name: integer} for this speed type, clamped to the setting's range."""
        return {name: _encode(f, getattr(self, f)) for name, f in SETTINGS[self.speed_type].items()}

    @classmethod
    def from_cli(cls, values, variant="D1M1", **shared):
        p = cls(variant=variant, **shared)
        return replace(p, **{f: values[name] / ENCODING[f][0]
                             for name, f in SETTINGS[p.speed_type].items() if name in values})

    def rounded(self):
        """The values the flight controller would really use after copying the CLI text."""
        return replace(self, **{f: _encode(f, getattr(self, f)) / scale for f, (scale, *_) in ENCODING.items()})

    def cli_text(self):
        """A copyable settings block for this speed type."""
        title = {"BASIC": "# --- BASIC (1D airspeed) settings ---",
                 "BASIC_3D": "# --- BASIC_3D (3D airspeed) settings ---"}[self.speed_type]
        lines = [f"set {name} = {value}" for name, value in self.to_cli().items()]
        return "\n".join([title, f"set tpa_speed_type = {self.speed_type}", *lines]) + "\n"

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
