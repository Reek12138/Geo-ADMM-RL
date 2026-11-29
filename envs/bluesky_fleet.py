"""Heterogeneous aircraft performance profiles aligned with BlueSky's aircraft catalog."""

from dataclasses import dataclass
from math import radians, tan

import torch


@dataclass(frozen=True)
class AircraftSpec:
    """Native BlueSky ICAO type and matched Plan B cruise kinematics."""

    icao: str
    category: str
    cruise_cas_min_kts: float
    cruise_cas_max_kts: float
    cas_min_kts: float
    cas_max_kts: float
    axmax_mps2: float
    vs_def_mps: float
    vs_max_mps: float
    bank_def_deg: float


# Every non-legacy ICAO type below matches a native BlueSky BS/aircraft/*.xml model.
AIRCRAFT_SPECS: dict[str, AircraftSpec] = {
    "B737": AircraftSpec(
        icao="B737", category="narrowbody_legacy",
        cruise_cas_min_kts=235.0, cruise_cas_max_kts=265.0,
        cas_min_kts=180.0, cas_max_kts=340.0,
        axmax_mps2=2.0, vs_def_mps=7.62, vs_max_mps=12.7, bank_def_deg=25.0,
    ),
    "B738": AircraftSpec(
        icao="B738", category="narrowbody",
        cruise_cas_min_kts=235.0, cruise_cas_max_kts=265.0,
        cas_min_kts=185.0, cas_max_kts=340.0,
        axmax_mps2=1.80, vs_def_mps=7.62, vs_max_mps=12.7, bank_def_deg=25.0,
    ),
    "A320": AircraftSpec(
        icao="A320", category="narrowbody",
        cruise_cas_min_kts=232.0, cruise_cas_max_kts=262.0,
        cas_min_kts=185.0, cas_max_kts=340.0,
        axmax_mps2=1.70, vs_def_mps=7.50, vs_max_mps=12.5, bank_def_deg=25.0,
    ),
    "B772": AircraftSpec(
        icao="B772", category="heavy_widebody",
        cruise_cas_min_kts=260.0, cruise_cas_max_kts=288.0,
        cas_min_kts=205.0, cas_max_kts=340.0,
        axmax_mps2=1.35, vs_def_mps=6.35, vs_max_mps=10.5, bank_def_deg=22.0,
    ),
    "A333": AircraftSpec(
        icao="A333", category="heavy_widebody",
        cruise_cas_min_kts=256.0, cruise_cas_max_kts=284.0,
        cas_min_kts=200.0, cas_max_kts=330.0,
        axmax_mps2=1.40, vs_def_mps=6.50, vs_max_mps=10.8, bank_def_deg=22.0,
    ),
    "0B744": AircraftSpec(
        icao="0B744", category="heavy_quad",
        cruise_cas_min_kts=265.0, cruise_cas_max_kts=292.0,
        cas_min_kts=210.0, cas_max_kts=340.0,
        axmax_mps2=1.25, vs_def_mps=5.85, vs_max_mps=9.8, bank_def_deg=20.0,
    ),
    "E190": AircraftSpec(
        icao="E190", category="regional_jet",
        cruise_cas_min_kts=222.0, cruise_cas_max_kts=248.0,
        cas_min_kts=175.0, cas_max_kts=320.0,
        axmax_mps2=2.10, vs_def_mps=8.50, vs_max_mps=13.5, bank_def_deg=27.0,
    ),
    "C550": AircraftSpec(
        icao="C550", category="business_jet",
        cruise_cas_min_kts=205.0, cruise_cas_max_kts=232.0,
        cas_min_kts=165.0, cas_max_kts=285.0,
        axmax_mps2=2.35, vs_def_mps=9.00, vs_max_mps=14.0, bank_def_deg=28.0,
    ),
    "DH8D": AircraftSpec(
        icao="DH8D", category="turboprop",
        cruise_cas_min_kts=192.0, cruise_cas_max_kts=215.0,
        cas_min_kts=155.0, cas_max_kts=250.0,
        axmax_mps2=1.50, vs_def_mps=5.60, vs_max_mps=9.5, bank_def_deg=25.0,
    ),
}

# Named fleet profiles for single-type sweeps and heterogeneous complex-airspace mixtures.
FLEET_PROFILES: dict[str, tuple[str, ...]] = {
    "b737": ("B737",),
    "b738": ("B738",),
    "a320": ("A320",),
    "b772": ("B772",),
    "a333": ("A333",),
    "b744": ("0B744",),
    "e190": ("E190",),
    "c550": ("C550",),
    "dh8d": ("DH8D",),
    "mixed_commercial": ("B772", "A333", "B738", "A320", "E190"),
    "mixed_full": ("B772", "B738", "A320", "E190", "C550", "DH8D"),
    "mixed_curriculum": ("B737", "B737", "B738", "A320", "B772", "A333", "E190", "C550", "DH8D"),
}


def validate_fleet_profile(profile: str) -> str:
    if profile not in FLEET_PROFILES:
        raise ValueError(f"Unknown fleet profile {profile!r}; expected one of {tuple(FLEET_PROFILES)}")
    return profile


def is_legacy_fleet(profile: str) -> bool:
    return validate_fleet_profile(profile) == "b737"


def sample_fleet_indices(profile: str, envs: int, aircraft: int, rng: torch.Generator, device) -> torch.Tensor:
    """Assign each aircraft slot to a member index within FLEET_PROFILES[profile]."""
    members = FLEET_PROFILES[validate_fleet_profile(profile)]
    if len(members) == 1:
        return torch.zeros((envs, aircraft), dtype=torch.long, device=device)
    return torch.randint(0, len(members), (envs, aircraft), generator=rng, device=device)


def fleet_specs(profile: str) -> tuple[AircraftSpec, ...]:
    return tuple(AIRCRAFT_SPECS[name] for name in FLEET_PROFILES[validate_fleet_profile(profile)])


def sample_fleet_cas_kts(profile: str, indices: torch.Tensor, rng: torch.Generator, dtype=torch.float32) -> torch.Tensor:
    """Sample per-aircraft cruise CAS within each assigned aircraft type's realistic band."""
    specs = fleet_specs(profile)
    lo = torch.tensor([s.cruise_cas_min_kts for s in specs], device=indices.device, dtype=dtype)[indices]
    hi = torch.tensor([s.cruise_cas_max_kts for s in specs], device=indices.device, dtype=dtype)[indices]
    return lo + (hi - lo) * torch.rand(indices.shape, generator=rng, device=indices.device, dtype=dtype)


def fleet_icaos(profile: str, indices_1d) -> list[str]:
    members = FLEET_PROFILES[validate_fleet_profile(profile)]
    return [members[int(idx)] for idx in indices_1d]


def fleet_kinematics_tensors(profile: str, indices: torch.Tensor, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Return `[E, N]` Plan B kinematics tensors matching each aircraft's assigned type."""
    specs = fleet_specs(profile)
    device = indices.device
    kts_to_mps = 0.5144444444444445

    def lookup(values):
        return torch.tensor(values, device=device, dtype=dtype)[indices]

    return {
        "axmax_mps2": lookup([s.axmax_mps2 for s in specs]),
        "vs_def_mps": lookup([s.vs_def_mps for s in specs]),
        "vs_max_mps": lookup([s.vs_max_mps for s in specs]),
        "tan_bank": lookup([tan(radians(s.bank_def_deg)) for s in specs]),
        "cas_min_mps": lookup([s.cas_min_kts * kts_to_mps for s in specs]),
        "cas_max_mps": lookup([s.cas_max_kts * kts_to_mps for s in specs]),
    }
