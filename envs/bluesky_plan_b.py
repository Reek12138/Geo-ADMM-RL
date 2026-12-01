"""Accelerator-resident Geo-ADMM rollout adapter for TorchVecAirspaceEnv."""

from dataclasses import fields, replace
from math import cos

import torch
from torch.nn.functional import one_hot

from bluesky.rl_gpu import TorchAirspaceState, TorchVecAirspaceEnv
from bluesky.rl_gpu.aero_torch import FT, G0, KTS, REARTH, vcas2tas_torch, vtas2cas_torch
from bluesky.rl_gpu.physics_torch import bearing_deg_torch, haversine_km_torch
from core.conflict_graph import cylinder_interval, native_vertical_radius
from envs.bluesky_fleet import (
    fleet_kinematics_tensors, is_legacy_fleet, sample_fleet_cas_kts, sample_fleet_indices, validate_fleet_profile,
)
from envs.bluesky_graph import METRES_PER_DEGREE, RADIANS, SCALE, traffic_graph
from envs.bluesky_traffic import sample_routes


class GeoTorchBlueSky(TorchVecAirspaceEnv):
    def __init__(self, config, *, family="upstream", perf=None, audit_physics=False, timed_departures=False,
                 correlated_yaw=False,
                 detection_metres=SCALE.detection, geodesic_navigation=False, cross_track_observation=False,
                 native_contact_tolerance=False, event_checks_per_decision=1, far_conflict_observation=False,
                 selected_altitude_observation=False, horizon_seconds=SCALE.horizon, fleet_profile="b737",
                 multi_scale_sensing_fraction=0.0):
        super().__init__(config, perf=perf)
        self.route_count = torch.zeros_like(self.step_counts, dtype=torch.long)
        if event_checks_per_decision < 1 or self.substeps % event_checks_per_decision:
            raise ValueError("Event checks per decision must divide the physics substeps")
        self.family = family
        self.audit_physics = audit_physics
        self.event_checks_per_decision = self.substeps if audit_physics else event_checks_per_decision
        self.timed_departures = timed_departures
        self.correlated_yaw = correlated_yaw
        self.observation_scale = replace(SCALE, detection=detection_metres, horizon=horizon_seconds)
        self.multi_scale_sensing_fraction = float(multi_scale_sensing_fraction)
        if not 0.0 <= self.multi_scale_sensing_fraction <= 0.5:
            raise ValueError("multi_scale_sensing_fraction must be in [0, 0.5]")
        self.fleet_profile = validate_fleet_profile(fleet_profile)
        self.kinematics = None
        self.fresh_kinematics = None
        self.geodesic_navigation = geodesic_navigation
        self.cross_track_observation = cross_track_observation
        self.far_conflict_observation = far_conflict_observation
        self.selected_altitude_observation = selected_altitude_observation
        self.native_contact_tolerance = native_contact_tolerance

    def _sample_envs(self, num_envs):
        if self.family == "upstream":
            state = super()._sample_envs(num_envs)
            self.fresh_category = torch.zeros(num_envs, dtype=torch.long, device=self.device)
            self.fresh_route_count = self.fresh_category
            self.fresh_kinematics = None
            return state
        cfg = self.cfg
        route = sample_routes(self.family, num_envs, cfg.max_aircraft, cfg.center_lat, cfg.center_lon,
                              cfg.airspace_half_km, self.gen, self.device, self.dtype,
                              timed_departures=self.timed_departures, correlated_yaw=self.correlated_yaw)
        cas_kts = route.cas_kts
        if is_legacy_fleet(self.fleet_profile):
            self.fresh_kinematics = None
        else:
            fleet_idx = sample_fleet_indices(self.fleet_profile, num_envs, cfg.max_aircraft, self.gen, self.device)
            cas_kts = sample_fleet_cas_kts(self.fleet_profile, fleet_idx, self.gen, self.dtype)
            self.fresh_kinematics = fleet_kinematics_tensors(self.fleet_profile, fleet_idx, self.dtype)
        alt, cas = route.altitude_ft * FT, cas_kts * KTS
        tas = vcas2tas_torch(cas, alt)
        heading = bearing_deg_torch(route.latitude, route.longitude, route.goal_latitude, route.goal_longitude)
        heading = (heading + route.yaw_deg) % 360.0
        angle = torch.deg2rad(heading)
        zero = torch.zeros_like(cas)
        self.fresh_category = route.category
        self.fresh_route_count = route.route_count
        self.fresh_departures = route.departure_seconds
        self.fresh_pending = route.active & (route.departure_seconds > 0)
        active = route.active & ~self.fresh_pending
        lnav = route.active & (route.yaw_deg == 0)
        return TorchAirspaceState(route.latitude, route.longitude, alt, tas, cas, heading, zero,
                                  tas * angle.cos(), tas * angle.sin(), tas, cas, alt, heading, zero,
                                  lnav, route.goal_latitude, route.goal_longitude, active)

    def reset(self):
        self.state = self._sample_envs(self.cfg.num_envs)
        self.kinematics = self.fresh_kinematics
        if self.selected_altitude_observation:
            self.route_altitude = self.state.alt.clone()
        self.step_counts.zero_()
        self.origins = torch.stack((self.state.lat, self.state.lon), dim=-1)
        self.category = self.fresh_category
        self.route_count = self.fresh_route_count
        if self.timed_departures:
            self.pending = self.fresh_pending
            self.departures = self.fresh_departures
            self.launched_aircraft = self.state.active.sum()
        self.traffic_draws = one_hot(self.category, 3).sum(dim=0)
        return self.get_observations()

    def _reset_masked_envs(self, done_mask):
        # The upstream bool(done_mask.any()) synchronizes the device on every step.
        fresh = self._sample_envs(self.cfg.num_envs)
        mask = done_mask.unsqueeze(-1)
        self.state = TorchAirspaceState(**{
            field.name: torch.where(mask, getattr(fresh, field.name), getattr(self.state, field.name))
            for field in fields(TorchAirspaceState)
        })
        if self.kinematics is not None and self.fresh_kinematics is not None:
            self.kinematics = {
                key: torch.where(mask, self.fresh_kinematics[key], self.kinematics[key])
                for key in self.kinematics
            }
        origins = torch.stack((fresh.lat, fresh.lon), dim=-1)
        self.origins = torch.where(mask.unsqueeze(-1), origins, self.origins)
        if self.selected_altitude_observation:
            self.route_altitude = torch.where(mask, fresh.alt, self.route_altitude)
        self.category = torch.where(done_mask, self.fresh_category, self.category)
        self.route_count = torch.where(done_mask, self.fresh_route_count, self.route_count)
        if self.timed_departures:
            self.pending = torch.where(mask, self.fresh_pending, self.pending)
            self.departures = torch.where(mask, self.fresh_departures, self.departures)
            self.launched_aircraft += (fresh.active & mask).sum()
        self.traffic_draws += (one_hot(self.fresh_category, 3) * mask).sum(dim=0)
        self.step_counts = torch.where(done_mask, 0, self.step_counts)

    def _step_physics_heterogeneous(self, state, simdt, n_substeps):
        """Vectorized per-aircraft heterogeneous kinematics matching TorchBlueSkyCore equations."""
        p = self.core.perf
        k = self.kinematics
        lat, lon, alt = state.lat, state.lon, state.alt
        tas, cas, hdg, vs = state.tas, state.cas, state.hdg, state.vs
        gsnorth, gseast, gs = state.gsnorth, state.gseast, state.gs
        sel_cas = torch.clamp(state.sel_cas, min=k["cas_min_mps"], max=k["cas_max_mps"])
        sel_alt = torch.clamp(state.sel_alt, p.alt_min_m, p.alt_max_m)
        sel_hdg = state.sel_hdg
        ap_vs = torch.where(
            state.sel_vs.abs() > 1e-4,
            torch.minimum(state.sel_vs.abs(), k["vs_max_mps"]),
            k["vs_def_mps"],
        )
        axmax = k["axmax_mps2"]
        tan_bank = k["tan_bank"]
        for _ in range(int(n_substeps)):
            lnav_hdg = bearing_deg_torch(lat, lon, state.goal_lat, state.goal_lon)
            cmd_hdg = torch.where(state.swlnav, lnav_hdg, sel_hdg)
            cmd_tas = vcas2tas_torch(sel_cas, alt)

            delta_spd = cmd_tas - tas
            need_ax = delta_spd.abs() > (simdt * axmax)
            ax = torch.where(need_ax, torch.sign(delta_spd) * axmax, torch.zeros_like(tas))
            tas_next = torch.where(need_ax, tas + ax * simdt, cmd_tas)

            turnrate_deg = torch.rad2deg((G0 * tan_bank) / torch.clamp(tas_next, min=p.eps))
            delhdg = torch.remainder(cmd_hdg - hdg + 180.0, 360.0) - 180.0
            swhdgsel = delhdg.abs() > (simdt * turnrate_deg)
            hdg_next = torch.remainder(
                torch.where(swhdgsel, hdg + simdt * turnrate_deg * torch.sign(delhdg), cmd_hdg),
                360.0,
            )

            delta_alt = sel_alt - alt
            capture_thr = 1.05 * torch.maximum((simdt * ap_vs).abs(), (simdt * vs).abs())
            swaltsel = delta_alt.abs() > capture_thr
            target_vs = torch.where(swaltsel, torch.sign(delta_alt) * ap_vs, torch.zeros_like(vs))
            delta_vs = target_vs - vs
            need_az = delta_vs.abs() > p.az_mps2
            az = torch.where(need_az, torch.sign(delta_vs) * p.az_mps2, torch.zeros_like(vs))
            vs_next = torch.where(need_az, vs + az * simdt, target_vs)

            hdg_rad = torch.deg2rad(hdg_next)
            gsnorth_next = tas_next * torch.cos(hdg_rad)
            gseast_next = tas_next * torch.sin(hdg_rad)
            gs_next = tas_next

            alt_next = torch.where(swaltsel, alt + vs_next * simdt, sel_alt)
            lat_next = lat + torch.rad2deg(simdt * gsnorth_next / REARTH)
            coslat = torch.clamp(torch.cos(torch.deg2rad(lat_next)), min=1e-4)
            lon_next = torch.remainder(
                lon + torch.rad2deg(simdt * gseast_next / coslat / REARTH) + 180.0,
                360.0,
            ) - 180.0
            cas_next = vtas2cas_torch(tas_next, alt_next)

            lat = torch.where(state.active, lat_next, lat)
            lon = torch.where(state.active, lon_next, lon)
            alt = torch.where(state.active, alt_next, alt)
            tas = torch.where(state.active, tas_next, tas)
            cas = torch.where(state.active, cas_next, cas)
            hdg = torch.where(state.active, hdg_next, hdg)
            vs = torch.where(state.active, vs_next, vs)
            gsnorth = torch.where(state.active, gsnorth_next, gsnorth)
            gseast = torch.where(state.active, gseast_next, gseast)
            gs = torch.where(state.active, gs_next, gs)
        return replace(state, lat=lat, lon=lon, alt=alt, tas=tas, cas=cas, hdg=hdg, vs=vs,
                       gsnorth=gsnorth, gseast=gseast, gs=gs, sel_cas=sel_cas, sel_alt=sel_alt)

    def _commands(self, state, actions):
        cfg = self.cfg
        cas, alt, heading = actions.masked_fill(~state.active.unsqueeze(-1), 0.0).unbind(dim=-1)
        cas_target = (state.cas / KTS + cas * cfg.max_speed_delta_kts).clamp(*cfg.cas_bounds_kts) * KTS
        alt_target = (state.alt / FT + alt * cfg.max_alt_delta_ft).clamp(*cfg.alt_bounds_ft) * FT
        offset = heading * cfg.max_hdg_delta_deg
        turn = offset.abs() > cfg.hdg_deadband_deg
        return replace(state, sel_cas=torch.where(cas != 0, cas_target, state.sel_cas),
                       sel_alt=torch.where(alt != 0, alt_target, state.sel_alt),
                       sel_hdg=torch.where(turn, (state.hdg + offset).remainder(360), state.sel_hdg),
                       swlnav=state.swlnav & ~turn)

    def _events(self, start, end, seconds, route=None):
        cfg = self.cfg
        metre_lon = METRES_PER_DEGREE * cos(cfg.center_lat * RADIANS)

        def position(state):
            return torch.stack(((state.lon - cfg.center_lon) * metre_lon,
                                (state.lat - cfg.center_lat) * METRES_PER_DEGREE, state.alt), dim=-1)

        origin, dest = position(start), position(end)
        delta = (dest - origin) / seconds
        rel = origin.unsqueeze(-2) - origin.unsqueeze(-3)
        velocity = delta.unsqueeze(-2) - delta.unsqueeze(-3)
        vertical_radius = cfg.collision_v_ft * FT - 1e-4
        if self.native_contact_tolerance:
            altitude_bound = torch.maximum(start.alt.abs(), end.alt.abs())
            vertical_radius = native_vertical_radius(altitude_bound, cfg.collision_v_ft * FT)
        _, _, contact = cylinder_interval(rel, velocity, cfg.collision_h_km * 1000, vertical_radius, seconds)
        pairs = start.active.unsqueeze(-1) & start.active.unsqueeze(-2) & self.distinct
        collision = (contact & pairs).any(dim=-1)
        arrival = start.active & ~collision & (
            haversine_km_torch(end.lat, end.lon, end.goal_lat, end.goal_lon) < cfg.arrival_dist_km
        )
        lat0, lon0 = self.origins.unbind(dim=-1)
        if route is None:
            route = bearing_deg_torch(lat0, lon0, end.goal_lat, end.goal_lon)
        travel = bearing_deg_torch(lat0, lon0, end.lat, end.lon)
        arc = haversine_km_torch(lat0, lon0, end.lat, end.lon) / 6371.0
        cross_track = (arc.sin() * ((travel - route) * RADIANS).sin()).clamp(-1, 1).asin().abs() * 6371.0
        exit_route = start.active & ~collision & ~arrival & (cross_track > 20.0)
        return collision, arrival, exit_route

    def _filter_entry_gate(self, state, due):
        """Hold due wave releases at the entry gate whenever live or peer traffic is within 8 km / 6.5 km 18s CPA."""
        if not due.any():
            return due
        cfg = self.cfg
        metre_lon = METRES_PER_DEGREE * cos(cfg.center_lat * RADIANS)
        x = (state.lon - cfg.center_lon) * metre_lon
        y = (state.lat - cfg.center_lat) * METRES_PER_DEGREE
        angle = state.hdg * RADIANS
        due_e = state.tas * angle.sin()
        due_n = state.tas * angle.cos()
        other_e = torch.where(state.active, state.gseast, due_e)
        other_n = torch.where(state.active, state.gsnorth, due_n)
        dx = x.unsqueeze(-1) - x.unsqueeze(-2)
        dy = y.unsqueeze(-1) - y.unsqueeze(-2)
        dvx = due_e.unsqueeze(-1) - other_e.unsqueeze(-2)
        dvy = due_n.unsqueeze(-1) - other_n.unsqueeze(-2)
        dist = torch.hypot(dx, dy)
        vv = (dvx * dvx + dvy * dvy).clamp_min(1e-6)
        t_cpa = (-(dx * dvx + dy * dvy) / vv).clamp(0.0, 18.0)
        cpa = torch.hypot(dx + dvx * t_cpa, dy + dvy * t_cpa)
        v_sep = cfg.collision_v_ft * FT - 1e-3
        in_vert = ((state.alt.unsqueeze(-1) - state.alt.unsqueeze(-2)).abs() < v_sep) | (
            (state.alt.unsqueeze(-1) - state.sel_alt.unsqueeze(-2)).abs() < v_sep
        )
        unsafe = in_vert & ((dist < 8000.0) | (cpa < 6500.0)) & self.distinct
        blocked_live = (unsafe & state.active.unsqueeze(-2)).any(dim=-1)
        slots = torch.arange(due.shape[-1], device=due.device)
        earlier = slots.unsqueeze(-1) > slots.unsqueeze(-2)
        blocked_peer = (unsafe & due.unsqueeze(-2) & earlier).any(dim=-1)
        return due & ~(blocked_live | blocked_peer)

    def step(self, actions):
        # Keep the original kernel path for historical throughput comparisons.
        groups = self.event_checks_per_decision
        heterogeneous = self.kinematics is not None
        if (self.family not in ("full_mixture", "complex_mixture", "universal_mixture", "real_airspace_mixture") and not heterogeneous
                and groups == 1 and not (self.audit_physics or self.native_contact_tolerance)):
            return super().step(actions)
        self.distinct = ~torch.eye(actions.shape[-2], dtype=torch.bool, device=self.device)
        state = self._commands(self.state, actions.to(self.dtype))
        # Goals and initial positions hold throughout the physics groups of one decision.
        route = bearing_deg_torch(*self.origins.unbind(dim=-1), state.goal_lat, state.goal_lon)
        collided, arrived, exits = (torch.zeros_like(state.active) for _ in range(3))
        ticks = self.substeps // groups
        for group in range(groups):
            if heterogeneous:
                next_state = self._step_physics_heterogeneous(state, simdt=self.cfg.sim_dt, n_substeps=ticks)
            else:
                next_state = self.core.step_physics(state, simdt=self.cfg.sim_dt, n_substeps=ticks)
            new_collision, new_arrival, new_exit = self._events(state, next_state, ticks * self.cfg.sim_dt, route)
            collided |= new_collision
            arrived |= new_arrival
            exits |= new_exit
            state = replace(next_state, active=state.active & ~(new_collision | new_arrival | new_exit))
            # Changing contact sampling should not also shift the scheduled traffic.
            if self.timed_departures and (self.audit_physics or group + 1 == groups):
                elapsed = (self.step_counts * self.substeps + (group + 1) * ticks) * self.cfg.sim_dt
                due = self.pending & (self.departures <= elapsed.unsqueeze(-1))
                launched = self._filter_entry_gate(state, due)
                deferred = due & ~launched
                if deferred.any():
                    self.departures = torch.where(deferred, elapsed.unsqueeze(-1) + 6.0, self.departures)
                self.pending = self.pending & ~launched
                self.launched_aircraft += launched.sum()
                angle = state.hdg * RADIANS
                state = replace(state, active=state.active | launched,
                                gs=torch.where(launched, state.tas, state.gs),
                                gsnorth=torch.where(launched, state.tas * angle.cos(), state.gsnorth),
                                gseast=torch.where(launched, state.tas * angle.sin(), state.gseast))
        self.state = state
        self.step_counts += 1
        remaining = state.active | self.pending if self.timed_departures else state.active
        timeout = (self.step_counts >= self.cfg.max_steps).unsqueeze(-1) & remaining
        done = (self.step_counts >= self.cfg.max_steps) | ~remaining.any(dim=-1)
        reward = (-0.1 * actions.abs().sum(dim=-1) + 200.0 * arrived - 50.0 * (collided | exits)
                  - 20.0 * timeout)
        info = {"arrivals": arrived.sum(dim=-1), "collisions": collided.sum(dim=-1), "exits": exits.sum(dim=-1),
                "collision_aircraft": collided,
                "timeouts": timeout.sum(dim=-1), "category": self.category, "route_count": self.route_count}
        self._reset_masked_envs(done)
        return self.get_observations(), reward, done, info

    def _observe_slice(self, sl, scale):
        s = self.state
        planned = self.route_altitude if self.selected_altitude_observation else s.sel_alt
        origin = self.origins[sl].unbind(dim=-1) if self.cross_track_observation else None
        return traffic_graph(
            latitude=s.lat[sl], longitude=s.lon[sl], altitude=s.alt[sl], heading=s.hdg[sl],
            east=s.gseast[sl], north=s.gsnorth[sl], vertical=s.vs[sl],
            goal_latitude=s.goal_lat[sl], goal_longitude=s.goal_lon[sl],
            planned_altitude=planned[sl], lnav=s.swlnav[sl], active=s.active[sl],
            center_latitude=self.cfg.center_lat, center_longitude=self.cfg.center_lon,
            airspace_half_km=self.cfg.airspace_half_km,
            cas=s.cas[sl], tas=s.tas[sl], selected_altitude=s.sel_alt[sl],
            scale=scale,
            geodesic_navigation=self.geodesic_navigation,
            route_origin=origin,
            far_conflict_observation=self.far_conflict_observation,
            selected_altitude_observation=self.selected_altitude_observation,
        )

    @property
    def aircraft_kinematics(self):
        """Return `[E, N, 4]` float32 tensor: `[vs_def_mps, cas_min_mps, cas_max_mps, bank_rad]`."""
        if self.kinematics is None:
            return None
        k = self.kinematics
        return torch.stack((
            k["vs_def_mps"], k["cas_min_mps"], k["cas_max_mps"], torch.atan(k["tan_bank"]),
        ), dim=-1).float()

    def get_observations(self):
        n_envs = self.state.lat.shape[0]
        n_aux = int(round(n_envs * self.multi_scale_sensing_fraction))
        if n_aux > 0 and n_aux < n_envs and self.observation_scale != SCALE:
            split = n_envs - n_aux
            g_main, p_main = self._observe_slice(slice(0, split), self.observation_scale)
            g_aux, p_aux = self._observe_slice(slice(split, n_envs), SCALE)
            graph = tuple(torch.cat((a, b), dim=0) for a, b in zip(g_main, g_aux, strict=True))
            self.physical = tuple(torch.cat((a, b), dim=0) for a, b in zip(p_main, p_aux, strict=True))
            return graph
        graph, self.physical = self._observe_slice(slice(None), self.observation_scale)
        return graph
