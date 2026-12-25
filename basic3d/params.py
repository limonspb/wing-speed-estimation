"""The complete parameter set, its CLI-style names and integer encodings."""
import json
import math
from dataclasses import asdict, dataclass, fields, replace

G = 9.80665
VARIANTS = {"V0": 0, "V1": 1, "V2": 2, "V3": 3}

# field: (CLI name, CLI units per SI/unit, min, max, True if the setting does not exist in Betaflight yet)
CLI = {
    "gravity": ("tpa_speed_basic_gravity", 100, 1, 65535, False),
    "delay": ("tpa_speed_basic_delay", 1000, 1, 65535, False),
    "pitch_offset": ("tpa_speed_pitch_offset", 10, -32768, 32767, False),
    "k_lift": ("tpa_speed_3d_lift", 1000, 1, 65535, True),
    "k_side": ("tpa_speed_3d_side", 1000, 1, 65535, True),
    "alpha0": ("tpa_speed_3d_aoa_offset", 10, -450, 450, True),
    "tau_x": ("tpa_speed_3d_tau_forward", 1000, 1, 65535, True),
    "tau_y": ("tpa_speed_3d_tau_side", 1000, 1, 65535, True),
    "tau_z": ("tpa_speed_3d_tau_normal", 1000, 1, 65535, True),
}


@dataclass(frozen=True)
class Params:
    # per aircraft, the existing three BASIC settings
    gravity: float = 0.5        # sqrt(1 / thrust-to-weight)
    delay: float = 1.0          # s
    pitch_offset: float = 0.0   # deg
    # per aircraft, new, variant V3 only
    k_lift: float = 0.4         # 1/m, CL_alpha * rho * S / (2 m)
    k_side: float = 0.05        # 1/m, side force equivalent
    alpha0: float = 0.0         # deg, body incidence of zero lift, optional
    # intended as shared constants
    tau_x: float = 2.0          # s
    tau_y: float = 2.0
    tau_z: float = 2.0
    variant: str = "V2"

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
    def from_cli(cls, values, variant="V2"):
        return cls(variant=variant, **{f: values[name] / scale
                                       for f, (name, scale, *_) in CLI.items() if name in values})

    def rounded(self):
        """The values the flight controller would really use after copying the CLI text."""
        return Params.from_cli(self.to_cli(), self.variant)

    def used_fields(self):
        used = ["gravity", "delay", "pitch_offset"]
        if self.variant in ("V2", "V3"):
            used += ["tau_x", "tau_y", "tau_z"]
        if self.variant == "V3":
            used += ["k_lift", "k_side", "alpha0"]
        return used

    def cli_text(self):
        values, used = self.to_cli(), self.used_fields()
        old = [f"set {CLI[f][0]} = {values[CLI[f][0]]}" for f in used if not CLI[f][4]]
        new = [f"# set {CLI[f][0]} = {values[CLI[f][0]]}" for f in used if CLI[f][4]]
        text = ["# existing Betaflight settings", "set tpa_speed_type = BASIC", *old]
        if new:
            text += ["", f"# PROPOSED names for BASIC 3D ({self.variant}), not in any firmware yet", *new]
        return "\n".join(text) + "\n"

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, d):
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


def load_params(path):
    with open(path) as f:
        d = json.load(f)
    return Params.from_json(d.get("params", d))
