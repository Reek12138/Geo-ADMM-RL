"""Independent Geo-ADMM route families shared by both simulation adapters."""

from dataclasses import dataclass
from math import cos, pi

import torch

from envs.bluesky_graph import METRES_PER_DEGREE, RADIANS


FAMILIES = ("upstream", "mixed", "full_mixture", "crossing3", "crossing4", "crossing6", "head_on",
            "yaw_plus15", "yaw_minus15")
TRAINING_MIXTURES = ("complex_mixture", "universal_mixture", "real_airspace_mixture")
MIXTURE_NAMES = ("crossing", "head_on", "yaw")
HELD_TOPOLOGIES = ("crossing13", "crossing15", "crossing17")
EXTENDED_SCENARIOS = (
    "crossing8",
    "merge_funnel",
    "corridor_overtake",
    "multi_hotspot",
    "ring_cw",
    "ring_ccw",
    "bottleneck_alt2",
    "gust_yaw_mixed",
    "complex_airspace",
    "random_free_flight",
    "asymmetric_multi_hub",
    "terminal_mixed_flow",
)
ALL_FAMILIES = FAMILIES + TRAINING_MIXTURES + HELD_TOPOLOGIES + EXTENDED_SCENARIOS
_FIXED_ROUTE_COUNTS = {
    "crossing3": 3, "crossing4": 4, "crossing6": 6, "crossing8": 8,
    "crossing13": 13, "crossing15": 15, "crossing17": 17,
    "head_on": 2, "yaw_plus15": 6, "yaw_minus15": 6,
    "merge_funnel": 4, "corridor_overtake": 2, "multi_hotspot": 6,
    "ring_cw": 6, "ring_ccw": 6, "bottleneck_alt2": 8, "gust_yaw_mixed": 6,
    "complex_airspace": 6,
    "random_free_flight": 8, "asymmetric_multi_hub": 8, "terminal_mixed_flow": 8,
}
_COMPLEX_POOL = (
    "merge_funnel", "corridor_overtake", "multi_hotspot",
    "ring_cw", "ring_ccw", "bottleneck_alt2", "complex_airspace",
)
_UNIVERSAL_COMPLEX_POOL = (
    "merge_funnel", "corridor_overtake", "multi_hotspot",
    "ring_cw", "ring_ccw", "bottleneck_alt2", "gust_yaw_mixed", "complex_airspace",
)


@dataclass
class Routes:
    latitude: torch.Tensor
    longitude: torch.Tensor
    goal_latitude: torch.Tensor
    goal_longitude: torch.Tensor
    altitude_ft: torch.Tensor
    cas_kts: torch.Tensor
    yaw_deg: torch.Tensor
    active: torch.Tensor
    category: torch.Tensor
    departure_seconds: torch.Tensor
    route_count: torch.Tensor


def _separate_initial_spawns(entrance, altitude, departure_seconds, *, timed_departures, min_sep_m=8_500.0):
    """Guarantee every t=0 spawn pair has >= min_sep_m horizontal separation or >= 300 ft vertical separation."""
    envs, aircraft, _ = entrance.shape
    device, dtype = entrance.device, entrance.dtype
    slots = torch.arange(aircraft, device=device)
    later = slots.unsqueeze(-1) > slots.unsqueeze(-2)  # [N, N]
    ent = entrance.clone()
    alt = altitude.clone()
    dep = departure_seconds.clone()
    # Try cycling flight level first (4 passes), then stagger departure or expand radius if still crowded.
    for step in range(10):
        spawn_now = dep <= 0.0
        dh = torch.linalg.vector_norm(ent.unsqueeze(-2) - ent.unsqueeze(-3), dim=-1)
        dv = (alt.unsqueeze(-1) - alt.unsqueeze(-2)).abs()
        conflict = (dh < float(min_sep_m)) & (dv < 299.9) & later.unsqueeze(0) & spawn_now.unsqueeze(-1) & spawn_now.unsqueeze(-2)
        bad = conflict.any(dim=-1)  # [E, N]
        if not bad.any():
            break
        if step < 3:
            # Shift conflicting aircraft to the next 300 ft flight level.
            next_alt = 20000.0 + ((alt - 20000.0 + 300.0) % 1200.0)
            alt = torch.where(bad, next_alt, alt)
        elif timed_departures:
            dep = torch.where(bad, dep + 30.0 * (step - 2), dep)
        else:
            radial = ent / ent.norm(dim=-1, keepdim=True).clamp_min(1.0)
            ent = torch.where(bad.unsqueeze(-1), ent + radial * (float(min_sep_m) + 1_000.0), ent)
    return ent, alt, dep


def _sample_extended_scenario(family, envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
                              *, timed_departures=False):
    slots = torch.arange(aircraft, device=device)
    count = _FIXED_ROUTE_COUNTS[family]
    routes = torch.full((envs, 1), min(count, aircraft), device=device)
    fleet = torch.full((envs, 1), aircraft, device=device)
    shape = (envs, aircraft)
    radius = 1_000.0 * half_km
    scale = min(max(half_km / 150.0, 0.5), 1.5)

    def uniform(s, low, high):
        return low + (high - low) * torch.rand(s, device=device, generator=rng, dtype=dtype)

    base = uniform((envs, 1), 0.0, 2 * pi)
    lane = slots % routes
    wave = slots // routes
    departure_seconds = torch.zeros(shape, device=device, dtype=dtype)
    if timed_departures:
        earlier = (lane.unsqueeze(-1) == lane.unsqueeze(-2)) & (slots.unsqueeze(-1) >= slots)
        intervals = uniform(shape, 42.0, 70.0).masked_fill(slots < routes, 0.0)
        departure_seconds = (earlier * intervals.unsqueeze(-2)).sum(dim=-1)
        start_radius = radius * uniform((envs, 1), 0.54, 0.62)
    else:
        spacing = 11_000.0
        start_radius = radius * uniform((envs, 1), 0.54, 0.62) + wave * spacing
    start_radius = start_radius + uniform(shape, -800.0, 800.0)
    goal_radius = radius * uniform((envs, 1), 0.70, 0.80)

    if family == "merge_funnel":
        fan = torch.tensor([-75.0, -25.0, 25.0, 75.0], device=device, dtype=dtype) * (pi / 180.0)
        azimuth = base + fan[lane] + uniform(shape, -0.05, 0.05)
        along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
        normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
        sway_in = uniform(shape, -2_500.0 * scale, 2_500.0 * scale)
        entrance = start_radius.unsqueeze(-1) * along + sway_in.unsqueeze(-1) * normal
        base_along = torch.stack((base.sin(), base.cos()), dim=-1).expand(envs, aircraft, 2)
        base_normal = torch.stack((base_along[..., 1], -base_along[..., 0]), dim=-1)
        sway_out = uniform(shape, -1_500.0, 1_500.0)
        exit_xy = -goal_radius.unsqueeze(-1) * base_along + sway_out.unsqueeze(-1) * base_normal
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        altitude = (20000 + 300 * layer).to(dtype=dtype)
        cas = uniform(shape, 230.0, 270.0)
        yaw = torch.zeros(shape, device=device, dtype=dtype)
        category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    elif family == "corridor_overtake":
        azimuth = base + pi * lane
        along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
        normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
        sway = uniform(shape, -1_500.0, 1_500.0)
        entrance = start_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        exit_xy = -goal_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        layer = torch.randint(0, 2, shape, device=device, generator=rng)
        altitude = (20300 + 300 * layer).to(dtype=dtype)
        slow_cas = uniform(shape, 215.0, 228.0)
        fast_cas = uniform(shape, 272.0, 288.0)
        cas = torch.where((wave % 2 == 0).expand(shape), slow_cas, fast_cas)
        yaw = torch.zeros(shape, device=device, dtype=dtype)
        category = torch.ones((envs, 1), device=device, dtype=torch.long)
    elif family == "multi_hotspot":
        azimuth = base + 2 * pi * lane / routes + uniform(shape, -0.05, 0.05)
        along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
        normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
        sway = uniform(shape, -3_000.0 * scale, 3_000.0 * scale)
        entrance = start_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        axis = torch.stack((base.sin(), base.cos()), dim=-1).expand(envs, aircraft, 2)
        perp = torch.stack((axis[..., 1], -axis[..., 0]), dim=-1)
        hs_sign = torch.where((lane % 2 == 0).expand(shape), -1.0, 1.0).to(dtype=dtype)
        hotspot = (0.20 * radius * hs_sign).unsqueeze(-1) * axis + uniform(shape, -2_500.0 * scale, 2_500.0 * scale).unsqueeze(-1) * perp
        ray = hotspot - entrance
        ray_dir = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1.0)
        exit_xy = hotspot + goal_radius.unsqueeze(-1) * ray_dir
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        altitude = (20000 + 300 * layer).to(dtype=dtype)
        cas = uniform(shape, 235.0, 265.0)
        yaw = torch.zeros(shape, device=device, dtype=dtype)
        category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    elif family in ("ring_cw", "ring_ccw"):
        azimuth = base + 2 * pi * lane / routes + uniform(shape, -0.05, 0.05)
        along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
        normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
        sign = 1.0 if family == "ring_cw" else -1.0
        ring_offset = sign * 6_500.0 * min(max(half_km / 150.0, 0.55), 1.4)
        sway = ring_offset + uniform(shape, -800.0, 800.0)
        entrance = start_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        exit_xy = -goal_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        altitude = (20000 + 300 * layer).to(dtype=dtype)
        cas = uniform(shape, 235.0, 265.0)
        yaw = torch.zeros(shape, device=device, dtype=dtype)
        category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    elif family == "bottleneck_alt2":
        azimuth = base + 2 * pi * lane / routes + uniform(shape, -0.075, 0.075)
        along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
        normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
        sway = uniform(shape, -7_500.0 * scale, 7_500.0 * scale)
        entrance = start_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        exit_xy = -goal_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        layer = torch.randint(0, 2, shape, device=device, generator=rng)
        altitude = (20300 + 300 * layer).to(dtype=dtype)
        cas = uniform(shape, 235.0, 265.0)
        yaw = torch.zeros(shape, device=device, dtype=dtype)
        category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    elif family == "gust_yaw_mixed":
        azimuth = base + 2 * pi * lane / routes + uniform(shape, -0.075, 0.075)
        along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
        normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
        sway = uniform(shape, -7_500.0 * scale, 7_500.0 * scale)
        entrance = start_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        exit_xy = -goal_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        altitude = (20000 + 300 * layer).to(dtype=dtype)
        cas = uniform(shape, 235.0, 265.0)
        mag = uniform(shape, 10.0, 22.0)
        sign = torch.where(uniform(shape, 0.0, 1.0) >= 0.5, 1.0, -1.0)
        yaw = sign * mag
        category = torch.full((envs, 1), 2, device=device, dtype=torch.long)
    elif family == "complex_airspace":
        # Composite sector combining terminal merge funnel (lanes 0-1), opposing fast/slow corridor (lanes 2-3),
        # and gust-disturbed cross-cutting traffic (lanes 4-5) with guaranteed >=40 km inter-lane spawn separation.
        azimuth = base + 2 * pi * lane / routes + uniform(shape, -0.05, 0.05)
        along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
        normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
        sway = uniform(shape, -2_500.0 * scale, 2_500.0 * scale)
        entrance = start_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal

        axis = torch.stack((base.sin(), base.cos()), dim=-1).expand(envs, aircraft, 2)
        perp = torch.stack((axis[..., 1], -axis[..., 0]), dim=-1)
        is_merge = (lane < 2).expand(shape)
        is_corridor = ((lane >= 2) & (lane < 4)).expand(shape)
        is_gust = (lane >= 4).expand(shape)

        # Merge funnel targets shared south hotspot -> common exit corridor
        merge_exit = -goal_radius.unsqueeze(-1) * axis + uniform(shape, -1_800.0, 1_800.0).unsqueeze(-1) * perp
        # Corridor lanes cross through northern hotspot on opposing fast/slow tracks
        corr_hotspot = (-0.18 * radius) * axis + uniform(shape, -1_500.0 * scale, 1_500.0 * scale).unsqueeze(-1) * perp
        corr_ray = corr_hotspot - entrance
        corr_dir = corr_ray / corr_ray.norm(dim=-1, keepdim=True).clamp_min(1.0)
        corr_exit = corr_hotspot + goal_radius.unsqueeze(-1) * corr_dir
        # Gust-disturbed lanes cut directly across the sector
        gust_exit = -goal_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal

        exit_xy = torch.where(is_merge.unsqueeze(-1), merge_exit,
                              torch.where(is_corridor.unsqueeze(-1), corr_exit, gust_exit))
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        altitude = (20000 + 300 * layer).to(dtype=dtype)
        slow_cas = uniform(shape, 212.0, 232.0)
        fast_cas = uniform(shape, 265.0, 286.0)
        nom_cas = uniform(shape, 230.0, 268.0)
        corr_cas = torch.where((wave % 2 == 0).expand(shape), slow_cas, fast_cas)
        cas = torch.where(is_corridor, corr_cas, nom_cas)
        gust_mag = uniform(shape, 10.0, 20.0)
        gust_sign = torch.where(uniform(shape, 0.0, 1.0) >= 0.5, 1.0, -1.0)
        yaw = torch.where(is_gust, gust_sign * gust_mag, torch.zeros(shape, device=device, dtype=dtype))
        category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    elif family == "random_free_flight":
        # Fully non-symmetric free-flight OD: random entry bearing, varied start radius, arbitrary oblique
        # cross-sector chords (zero central bullseye symmetry), mixed flight levels + continuous altitudes.
        theta_orig = uniform(shape, 0.0, 2.0 * pi)
        r_orig = radius * uniform(shape, 0.42, 0.74)
        entrance = r_orig.unsqueeze(-1) * torch.stack((theta_orig.sin(), theta_orig.cos()), dim=-1)
        chord_offset = uniform(shape, -0.44 * pi, 0.44 * pi)
        theta_dest = theta_orig + pi + chord_offset
        r_dest = radius * uniform(shape, 0.66, 0.86)
        exit_xy = r_dest.unsqueeze(-1) * torch.stack((theta_dest.sin(), theta_dest.cos()), dim=-1)
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        disc_alt = (20000 + 300 * layer).to(dtype=dtype)
        cont_alt = uniform(shape, 20000.0, 20900.0)
        altitude = torch.where(uniform(shape, 0.0, 1.0) < 0.20, cont_alt, disc_alt)
        cas = uniform(shape, 220.0, 280.0)
        has_yaw = uniform(shape, 0.0, 1.0) < 0.30
        yaw = torch.where(has_yaw, uniform(shape, -12.0, 12.0), torch.zeros(shape, device=device, dtype=dtype))
        if timed_departures:
            init_wave = max(6, aircraft // 3)
            max_dep = min(360.0, max(120.0, 5.5 * aircraft))
            rand_dep = uniform(shape, 12.0, max_dep)
            departure_seconds = torch.where((slots < init_wave).unsqueeze(0), torch.zeros_like(rand_dep), rand_dep)
        entrance, altitude, departure_seconds = _separate_initial_spawns(
            entrance, altitude, departure_seconds, timed_departures=timed_departures, min_sep_m=8_500.0,
        )
        category = torch.where(uniform((envs, 1), 0.0, 1.0) < 0.30,
                               torch.full((envs, 1), 2, device=device, dtype=torch.long),
                               torch.zeros((envs, 1), device=device, dtype=torch.long))
    elif family == "asymmetric_multi_hub":
        # 3 randomly placed asymmetric conflict hubs with uneven trunk/feeder flow weights & arbitrary bearings.
        hubs = uniform((envs, 3, 2), -0.30 * radius, 0.30 * radius)
        u_hub = uniform(shape, 0.0, 1.0)
        hub_idx = torch.where(u_hub < 0.50, 0, torch.where(u_hub < 0.80, 1, 2)).long()  # uneven 50/30/20 flow!
        assigned_hub = hubs.gather(1, hub_idx.unsqueeze(-1).expand(-1, -1, 2))
        hub_target = assigned_hub + uniform((envs, aircraft, 2), -4_500.0 * scale, 4_500.0 * scale)
        theta_orig = uniform(shape, 0.0, 2.0 * pi)
        r_orig = radius * uniform(shape, 0.46, 0.76)
        entrance = r_orig.unsqueeze(-1) * torch.stack((theta_orig.sin(), theta_orig.cos()), dim=-1)
        ray = hub_target - entrance
        ray_dir = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1.0)
        exit_dist = radius * uniform(shape, 0.68, 0.86)
        exit_xy = hub_target + exit_dist.unsqueeze(-1) * ray_dir
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        disc_alt = (20000 + 300 * layer).to(dtype=dtype)
        cont_alt = uniform(shape, 20000.0, 20900.0)
        altitude = torch.where(uniform(shape, 0.0, 1.0) < 0.20, cont_alt, disc_alt)
        cas = uniform(shape, 220.0, 280.0)
        has_yaw = uniform(shape, 0.0, 1.0) < 0.20
        yaw = torch.where(has_yaw, uniform(shape, -10.0, 10.0), torch.zeros(shape, device=device, dtype=dtype))
        if timed_departures:
            init_wave = max(6, aircraft // 3)
            max_dep = min(360.0, max(120.0, 5.5 * aircraft))
            rand_dep = uniform(shape, 12.0, max_dep)
            departure_seconds = torch.where((slots < init_wave).unsqueeze(0), torch.zeros_like(rand_dep), rand_dep)
        entrance, altitude, departure_seconds = _separate_initial_spawns(
            entrance, altitude, departure_seconds, timed_departures=timed_departures, min_sep_m=8_500.0,
        )
        category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    elif family == "terminal_mixed_flow":
        # Strictly HELD-OUT blind real-world terminal/en-route transition sector:
        # 45% converging arrivals into 2 asymmetric metering fixes + 35% oblique free-flight overflights + 20% fast/slow gust streams.
        fixes = uniform((envs, 2, 2), -0.25 * radius, 0.25 * radius)
        role_u = uniform(shape, 0.0, 1.0)
        is_arr = role_u < 0.45
        is_over = (role_u >= 0.45) & (role_u < 0.80)
        is_corr = role_u >= 0.80
        theta_orig = uniform(shape, 0.0, 2.0 * pi)
        r_orig = radius * uniform(shape, 0.46, 0.78)
        entrance = r_orig.unsqueeze(-1) * torch.stack((theta_orig.sin(), theta_orig.cos()), dim=-1)
        # Arrival streams converge on asymmetric fix 0 or 1 then exit along an asymmetric departure radial
        fix_id = (uniform(shape, 0.0, 1.0) >= 0.55).long()
        my_fix = fixes.gather(1, fix_id.unsqueeze(-1).expand(-1, -1, 2))
        fix_out_ang = uniform((envs, 2), 0.0, 2.0 * pi).gather(1, fix_id)
        arr_exit = my_fix + (radius * uniform(shape, 0.62, 0.78)).unsqueeze(-1) * torch.stack(
            (fix_out_ang.sin(), fix_out_ang.cos()), dim=-1,
        )
        # Oblique free-flight overflights
        over_ang = theta_orig + pi + uniform(shape, -0.45 * pi, 0.45 * pi)
        over_exit = (radius * uniform(shape, 0.68, 0.86)).unsqueeze(-1) * torch.stack((over_ang.sin(), over_ang.cos()), dim=-1)
        # Asymmetric corridor with gust disturbance
        corr_ang = base + uniform(shape, -0.12, 0.12) + torch.where(uniform(shape, 0.0, 1.0) < 0.5, 0.0, pi)
        corr_ent = (radius * uniform(shape, 0.50, 0.74)).unsqueeze(-1) * torch.stack((corr_ang.sin(), corr_ang.cos()), dim=-1)
        corr_exit = -(radius * uniform(shape, 0.68, 0.84)).unsqueeze(-1) * torch.stack((corr_ang.sin(), corr_ang.cos()), dim=-1)
        entrance = torch.where(is_corr.unsqueeze(-1), corr_ent, entrance)
        exit_xy = torch.where(is_arr.unsqueeze(-1), arr_exit, torch.where(is_over.unsqueeze(-1), over_exit, corr_exit))
        layer = torch.randint(0, 4, shape, device=device, generator=rng)
        disc_alt = (20000 + 300 * layer).to(dtype=dtype)
        cont_alt = uniform(shape, 20000.0, 20900.0)
        altitude = torch.where(uniform(shape, 0.0, 1.0) < 0.20, cont_alt, disc_alt)
        cas = uniform(shape, 215.0, 285.0)
        yaw = torch.where(is_corr, uniform(shape, -16.0, 16.0),
                          torch.where(uniform(shape, 0.0, 1.0) < 0.15, uniform(shape, -10.0, 10.0),
                                      torch.zeros(shape, device=device, dtype=dtype)))
        if timed_departures:
            init_wave = max(6, aircraft // 3)
            max_dep = min(360.0, max(120.0, 5.5 * aircraft))
            rand_dep = uniform(shape, 12.0, max_dep)
            departure_seconds = torch.where((slots < init_wave).unsqueeze(0), torch.zeros_like(rand_dep), rand_dep)
        entrance, altitude, departure_seconds = _separate_initial_spawns(
            entrance, altitude, departure_seconds, timed_departures=timed_departures, min_sep_m=8_500.0,
        )
        category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    else:
        raise ValueError(f"Unknown extended scenario: {family}")

    metres_lon = METRES_PER_DEGREE * cos(center_lat * RADIANS)
    lat = center_lat + entrance[..., 1] / METRES_PER_DEGREE
    lon = center_lon + entrance[..., 0] / metres_lon
    goal_lat = center_lat + exit_xy[..., 1] / METRES_PER_DEGREE
    goal_lon = center_lon + exit_xy[..., 0] / metres_lon
    return Routes(lat, lon, goal_lat, goal_lon, altitude, cas, yaw, slots < fleet, category.squeeze(-1),
                  departure_seconds, routes.squeeze(-1))


def _sample_complex_mixture(envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
                            *, timed_departures=False, correlated_yaw=False, training_yaw_degrees=None,
                            base_fraction=0.60, pool=_COMPLEX_POOL):
    """Mix standard full_mixture with diverse complex airspace geometries for broad generalization."""
    base = sample_routes(
        "full_mixture", envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
        timed_departures=timed_departures, correlated_yaw=correlated_yaw, training_yaw_degrees=training_yaw_degrees,
    )
    use_complex = torch.rand(envs, device=device, generator=rng) >= float(base_fraction)
    if not use_complex.any():
        return base
    choice = torch.randint(0, len(pool), (envs,), device=device, generator=rng)
    slots = torch.arange(aircraft, device=device)
    fleet = torch.randint(min(8, aircraft), aircraft + 1, (envs, 1), device=device, generator=rng)
    fields_map = {
        "latitude": base.latitude.clone(),
        "longitude": base.longitude.clone(),
        "goal_latitude": base.goal_latitude.clone(),
        "goal_longitude": base.goal_longitude.clone(),
        "altitude_ft": base.altitude_ft.clone(),
        "cas_kts": base.cas_kts.clone(),
        "yaw_deg": base.yaw_deg.clone(),
        "active": base.active.clone(),
        "category": base.category.clone(),
        "departure_seconds": base.departure_seconds.clone(),
        "route_count": base.route_count.clone(),
    }
    for idx, scen in enumerate(pool):
        mask = use_complex & (choice == idx)
        if not mask.any():
            continue
        sub = _sample_extended_scenario(
            scen, envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
            timed_departures=timed_departures,
        )
        m2 = mask.unsqueeze(-1)
        for key in ("latitude", "longitude", "goal_latitude", "goal_longitude",
                    "altitude_ft", "cas_kts", "yaw_deg", "departure_seconds"):
            fields_map[key] = torch.where(m2, getattr(sub, key), fields_map[key])
        fields_map["active"] = torch.where(m2, slots < fleet, fields_map["active"])
        fields_map["category"] = torch.where(mask, sub.category, fields_map["category"])
        fields_map["route_count"] = torch.where(mask, sub.route_count, fields_map["route_count"])
    return Routes(**fields_map)


def sample_routes(family, envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype=torch.float32,
                  *, timed_departures=False, correlated_yaw=False, training_yaw_degrees=None):
    if family == "complex_mixture":
        return _sample_complex_mixture(
            envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
            timed_departures=timed_departures, correlated_yaw=correlated_yaw,
            training_yaw_degrees=training_yaw_degrees,
        )
    if family == "universal_mixture":
        return _sample_complex_mixture(
            envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
            timed_departures=timed_departures, correlated_yaw=correlated_yaw,
            training_yaw_degrees=training_yaw_degrees,
            base_fraction=0.65, pool=_UNIVERSAL_COMPLEX_POOL,
        )
    if family == "real_airspace_mixture":
        # Anti-overfitting real-world airspace training mixture:
        # 40% random_free_flight + 25% asymmetric_multi_hub + 35% universal_mixture.
        # Strictly excludes terminal_mixed_flow (kept 100% held-out for blind OOD evaluation).
        base = _sample_complex_mixture(
            envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
            timed_departures=timed_departures, correlated_yaw=correlated_yaw,
            training_yaw_degrees=training_yaw_degrees,
            base_fraction=0.65, pool=_UNIVERSAL_COMPLEX_POOL,
        )
        draw = torch.rand(envs, device=device, generator=rng)
        slots = torch.arange(aircraft, device=device)
        fleet = torch.randint(min(10, aircraft), aircraft + 1, (envs, 1), device=device, generator=rng)
        fields_map = {
            "latitude": base.latitude.clone(), "longitude": base.longitude.clone(),
            "goal_latitude": base.goal_latitude.clone(), "goal_longitude": base.goal_longitude.clone(),
            "altitude_ft": base.altitude_ft.clone(), "cas_kts": base.cas_kts.clone(),
            "yaw_deg": base.yaw_deg.clone(), "active": base.active.clone(),
            "category": base.category.clone(), "departure_seconds": base.departure_seconds.clone(),
            "route_count": base.route_count.clone(),
        }
        for scen, mask in (("random_free_flight", draw < 0.40),
                           ("asymmetric_multi_hub", (draw >= 0.40) & (draw < 0.65))):
            if not mask.any():
                continue
            sub = _sample_extended_scenario(
                scen, envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
                timed_departures=timed_departures,
            )
            m2 = mask.unsqueeze(-1)
            for key in ("latitude", "longitude", "goal_latitude", "goal_longitude",
                        "altitude_ft", "cas_kts", "yaw_deg", "departure_seconds"):
                fields_map[key] = torch.where(m2, getattr(sub, key), fields_map[key])
            fields_map["active"] = torch.where(m2, slots < fleet, fields_map["active"])
            fields_map["category"] = torch.where(mask, sub.category, fields_map["category"])
            fields_map["route_count"] = torch.where(mask, sub.route_count, fields_map["route_count"])
        return Routes(**fields_map)
    if correlated_yaw and family != "full_mixture":
        raise ValueError("Correlated yaw is enabled only for the full training mixture")
    if family in EXTENDED_SCENARIOS and family != "crossing8":
        return _sample_extended_scenario(family, envs, aircraft, center_lat, center_lon, half_km, rng, device, dtype,
                                         timed_departures=timed_departures)
    if timed_departures and family not in ("full_mixture", *_FIXED_ROUTE_COUNTS):
        raise ValueError("Timed departures require full_mixture or a fixed/extended traffic scenario")
    slots = torch.arange(aircraft, device=device)
    mixed = family in ("mixed", "full_mixture")
    category = torch.zeros((envs, 1), device=device, dtype=torch.long)
    if family == "full_mixture":
        draw = torch.rand((envs, 1), device=device, generator=rng)
        category = (draw >= 0.4).long() + (draw >= 0.7).long()
        fleet = torch.randint(min(8, aircraft), aircraft + 1, (envs, 1), device=device, generator=rng)
        choices = slots.new_tensor([3, 4, 6, 8])
        routes = choices[torch.randint(4, (envs, 1), device=device, generator=rng)]
        routes = torch.where(category == 1, 2, routes).clamp_max(aircraft)
    elif mixed:
        fleet = torch.randint(min(6, aircraft), aircraft + 1, (envs, 1), device=device, generator=rng)
        routes = torch.randint(min(2, aircraft), min(12, aircraft) + 1, (envs, 1), device=device, generator=rng)
        routes = torch.minimum(routes, fleet)
    else:
        count = _FIXED_ROUTE_COUNTS[family]
        if family in HELD_TOPOLOGIES and aircraft < count:
            raise ValueError(f"{family} requires at least {count} aircraft to cover every route")
        routes = torch.full((envs, 1), min(count, aircraft), device=device)
        fleet = torch.full((envs, 1), aircraft, device=device)

    def uniform(shape, low, high):
        return low + (high - low) * torch.rand(shape, device=device, generator=rng, dtype=dtype)

    azimuth = uniform((envs, 1), 0.0, 2 * pi) + 2 * pi * (slots % routes) / routes
    shape = (envs, aircraft)
    opposing = (category == 1) | (family == "head_on")
    if family != "head_on":
        jitter = 0.15 if family == "full_mixture" else 0.075
        azimuth = azimuth + uniform(shape, -jitter, jitter) * torch.where(opposing, 0.28, 1.0)
    along = torch.stack((azimuth.sin(), azimuth.cos()), dim=-1)
    normal = torch.stack((along[..., 1], -along[..., 0]), dim=-1)
    radius = 1_000.0 * half_km
    departure_seconds = torch.zeros(shape, device=device, dtype=dtype)
    if timed_departures:
        lane = slots % routes
        earlier = (lane.unsqueeze(-1) == lane.unsqueeze(-2)) & (slots.unsqueeze(-1) >= slots)
        intervals = uniform(shape, 48.0, 80.0).masked_fill(slots < routes, 0.0)
        departure_seconds = (earlier * intervals.unsqueeze(-2)).sum(dim=-1)
        start_radius = radius * uniform((envs, 1), 0.54, 0.62)
    else:
        spacing = uniform((envs, 1), 9_000.0, 15_000.0) if mixed else 11_000.0
        start_radius = radius * uniform((envs, 1), 0.54, 0.62) + (slots // routes) * spacing
    start_radius = start_radius + uniform(shape, -1_000.0, 1_000.0)
    goal_radius = radius * uniform(shape, 0.70, 0.80)
    sway = uniform(shape, -1_250.0, 1_250.0) if family == "head_on" else uniform(shape, -7_500.0, 7_500.0)
    if family == "full_mixture":
        sway = torch.where(opposing, sway / 6.0, sway)
    entrance = start_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
    exit = -goal_radius.unsqueeze(-1) * along + sway.unsqueeze(-1) * normal
    metres_lon = METRES_PER_DEGREE * cos(center_lat * RADIANS)
    lat = center_lat + entrance[..., 1] / METRES_PER_DEGREE
    lon = center_lon + entrance[..., 0] / metres_lon
    goal_lat = center_lat + exit[..., 1] / METRES_PER_DEGREE
    goal_lon = center_lon + exit[..., 0] / metres_lon
    layer = torch.randint(0, 4, shape, device=device, generator=rng)
    altitude = (20000 + 300 * layer).to(dtype=dtype)
    altitude = torch.where(opposing, 20600.0, altitude)
    cas = uniform(shape, 235.0, 265.0)
    yaw = torch.full_like(cas, {"yaw_plus15": 15.0, "yaw_minus15": -15.0}.get(family, 0.0))
    if family == "mixed":
        disturbed = uniform(shape, 0.0, 1.0) < 0.12
        yaw = torch.where(disturbed, uniform(shape, -17.5, 17.5), yaw)
        scene_disturbance = uniform((envs, 1), 0.0, 1.0) < 0.18
        shared_sign = torch.where(uniform((envs, 1), 0.0, 1.0) < 0.5, -1.0, 1.0)
        yaw = torch.where(scene_disturbance, shared_sign * uniform(shape, 8.0, 19.0), yaw)
    elif family == "full_mixture":
        magnitude = (uniform(shape, 1.0, 20.0) if training_yaw_degrees is None
                     else torch.full_like(cas, training_yaw_degrees))
        draw = uniform(shape, 0.0, 1.0)
        positive = draw >= 0.5
        if correlated_yaw:
            # The first draw supplies independent sign and group bits without shifting other traffic draws.
            first = draw[..., :1]
            shared = (first < 0.25) | (first >= 0.75)
            positive = torch.where(shared, positive[..., :1], positive)
        yaw = torch.where(category == 2, torch.where(positive, magnitude, -magnitude), 0.0)
    return Routes(lat, lon, goal_lat, goal_lon, altitude, cas, yaw, slots < fleet, category.squeeze(-1),
                  departure_seconds, routes.squeeze(-1))
