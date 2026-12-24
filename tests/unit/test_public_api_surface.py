"""The contract of solar_challenge's public surface: what `import solar_challenge` serves, and the frozen forms a consumer builds against.

Its sections, in order, each under a `# ===` banner; a `# ---` banner opens a part of one:

- The frozen forms: FROZEN_SURFACE, FROZEN_CLOSURE, FROZEN_MEMBERS and FROZEN_CALLS,
  the locks holding the package to them, the member guards, which accept the writes to
  self that REVIEWED_COMPUTED_NAME_WRITES lists, and the guard that every pinned
  dataclass is frozen, but those UNFROZEN_PINNED_DATACLASSES lists with the task that
  freezes each.
  A surface change edits the frozen tables' rows, and adds its release note,
  docs/unreleased/domain-library-consumption/<task id>.md, in the same commit.
- The drift report: how a failing lock names each drifted path with its frozen and
  current forms, labels each additive or breaking, and says what each kind needs.
- Changes since the last release: UNRELEASED lists each path whose form differs from
  the released snapshot, tests/_released_surface.py, with the task that last changed it;
  each task it names has its release note; and the snapshot is of the package's version.
- Name resolution: every exported name resolves to its typed import, the object the
  package's `if TYPE_CHECKING:` block imports under that name; dir() lists the exported
  names, and an unknown name raises AttributeError; and each EXPECTED_KIND name resolves
  to the kind it pins.
- The runtime tables, __all__, _SYMBOL_MODULE and _SOURCE_NAME, agree at import.
- The package imports without pvlib, and the first access of a name loads pvlib exactly
  when the submodule its typed import comes from is in PVLIB_IMPORTING_SUBMODULES.
"""

import abc
import ast
import dataclasses
import enum
import functools
import inspect
import json
import subprocess
import sys
import types
import typing
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path

import pytest

import solar_challenge
import solar_challenge.dispatch as _dispatch
import solar_challenge.tariff as _tariff
from tests._release_notes import CONSUMPTION_DOC, note_path
from tests._released_surface import (
    RELEASED_CALLS,
    RELEASED_CLOSURE,
    RELEASED_MEMBERS,
    RELEASED_SURFACE,
    RELEASED_VERSION,
)
from tests._surface_forms import (
    is_additive_change,
    is_additive_member_change,
    is_frozen_dataclass,
    member_forms,
    signature_closure,
    surface_form,
    undeclared_attributes,
    unset_attributes,
)


# ===========================================================================
# The frozen forms, and the locks holding the package to them
# ===========================================================================


# ---------------------------------------------------------------------------
# The public names, each with its frozen surface form
#
# The keys are grouped by origin module.  Each value is the name's
# surface_form (tests/_surface_forms.py): a class's or routine's signature, a
# class's following its kind where it has one, e.g.
# 'dataclass[eq, frozen, match_args] (...)'; an Enum's
# members, aliases included; or a constant's type, then a mapping's entries or a
# list's or tuple's items, e.g. 'dict {1: float}'.  Any add/remove to __all__
# must be reflected in the keys, and any change to a name's form in its value;
# the tests below fail naming the drifted symbol(s).  Each value stays on one
# line, so the current form a failure prints pastes in verbatim.
# ---------------------------------------------------------------------------
FROZEN_SURFACE: dict[str, str] = {
    # --- finance / bill engine (finance.py) ---
    "bill": "(*, period_days: float, generation_kwh: float, demand_kwh: float, self_consumption_kwh: float, import_kwh: float, import_cost_gbp: float, baseline_import_cost_gbp: float, finance: FinanceConfig) -> BillBreakdown",
    "householder_bill": "(summary: SummaryStatistics, window_self_consumption_kwh: float, finance: FinanceConfig) -> BillBreakdown",
    "bill_distribution": "(summaries: Sequence[SummaryStatistics], finance: FinanceConfig) -> BillDistribution",
    "BillBreakdown": "dataclass[eq, frozen, match_args] (standing_charge_gbp: float, import_cost_gbp: float, own_use_payment_gbp: float, vat_gbp: float, total_outlay_gbp: float, own_use_vat_gbp: float, cbs_amount_due_gbp: float, self_consumption_saving_gbp: float, baseline_bill_gbp: float, saving_vs_baseline_gbp: float, saving_pct: float, self_consumption_fraction: float) -> None",
    "BillDistribution": "dataclass[eq, frozen, match_args] (representative: BillBreakdown, per_home_total_outlay_gbp: tuple[float, ...], min_gbp: float, mean_gbp: float, median_gbp: float, max_gbp: float, annualised_from: SimulationWindow, grid_charge_forecasts: tuple[Literal['pv_blind', 'trailing_14_days', 'perfect_foresight'], ...] = ()) -> None",
    "CostRecoverySolution": "dataclass[eq, frozen, match_args] (own_use_rate_pence_per_kwh: float, outlay: BillDistribution, representative_outlay_gbp: float, net_surplus_per_home_per_year_gbp: float, saving_vs_baseline_gbp: float, saving_pct: float, feasible: bool, binding: str) -> None",
    "FinanceConfig": "dataclass[eq, frozen, match_args] (standing_charge_pence_per_day: float, vat_rate: float = 0.05, retail_baseline_rate_pence_per_kwh: float = 23.0, self_consumption_override: float | None = None, pv_cost_per_kwp_gbp: float = 1000.0, roof_fit_cost_gbp: float = 1000.0, battery_cost_per_kwh_gbp: float = 250.0, inverter_cost_per_kw_gbp: float = 0.0, grant_gbp: float = 250000.0, equity_fraction: float = 0.75, loan_term_years: int = 15, loan_rate: float = 0.07, opex_per_home_per_year_gbp: float = 131.0, asset_life_years: int = 25, own_use_rate_pence_per_kwh: float = 15.0, retained_cash_floor_per_home_per_year_gbp: float = 27.0, grid_services_model: NoGridServices | FlatGridServices | GridServicesEventsConfig = NoGridServices(), battery_inverter_cost_per_kw_gbp: float = 0.0) -> None",
    # --- cost-recovery solve (projection.py) ---
    "solve_cost_recovery_rate": "(scenario: ScenarioConfig, finance: FinanceConfig, *, simulate: Callable[[FleetConfig, Timestamp, Timestamp], FleetResults]) -> CostRecoverySolution",
    # --- signature-closure types ---
    "SummaryStatistics": "dataclass[eq, frozen, match_args] (total_generation_kwh: float, total_demand_kwh: float, total_self_consumption_kwh: float, total_grid_import_kwh: float, total_grid_export_kwh: float, total_battery_charge_kwh: float, total_battery_discharge_kwh: float, peak_generation_kw: float, peak_demand_kw: float, self_consumption_ratio: float, grid_dependency_ratio: float, export_ratio: float, window: SimulationWindow, total_import_cost_gbp: float, total_export_revenue_gbp: float, net_cost_gbp: float, strategy_name: str = 'self_consumption', total_grid_charge_cost_gbp: float = 0.0, total_grid_charge_kwh: float = 0.0, pricing: RunPricing | None = None, grid_charge_forecast: Literal['pv_blind', 'trailing_14_days', 'perfect_foresight'] | None = None, *, load_energy_kwh: Mapping[LoadKind, float], total_battery_export_kwh: float = 0.0) -> None",
    "ScenarioConfig": "dataclass[eq, frozen, match_args] (name: str, period: SimulationWindow, description: str = '', location: Location | None = None, homes: tuple[HomeConfig, ...] = (), home: HomeConfig | None = None, seg_tariff_pence_per_kwh: float | None = None, finance: FinanceConfig | None = None, flex_band: GridServicesBand | None = None) -> None",
    "FleetConfig": "dataclass[eq, frozen, match_args] (homes: tuple[HomeConfig, ...] = (), name: str = '') -> None",
    "FleetResults": "dataclass[eq, frozen, match_args] (per_home_results: tuple[SimulationResults, ...], home_configs: tuple[HomeConfig, ...]) -> None",
    # --- fleet execution (fleet.py) ---
    "FleetRunner": "dataclass[eq, frozen, match_args] (weather: WeatherProvider, home_simulator: HomeSimulator, parallel: bool = True, max_workers: int | None = None) -> None",
    "FleetSimulator": "(*args, **kwargs)",
    "HomeSimulator": "(*args, **kwargs)",
    "FleetSimulate": "_CallableGenericAlias",
    "HomesDone": "_CallableGenericAlias",
    # --- dispatch (dispatch.py) ---
    "DispatchStrategy": "()",
    "DispatchDecision": "dataclass[eq, frozen, match_args] (charge_kw: float, discharge_kw: float, grid_charge_kw: float = 0.0, export_kw: float = 0.0) -> None",
    "GridChargeContext": "dataclass[eq, frozen, match_args] (current_rate: float, peak_rate: float, is_cheap_period: bool, target_soc_kwh: float, max_charge_kw: float, round_trip_efficiency: float, charge_efficiency: float, useful_charge_ceiling_kwh: float | None = None) -> None",
    "compute_grid_charge_power_kw": "(ctx: GridChargeContext, *, battery_soc_kwh: float, pv_charge_power_kw: float, timestep_minutes: float) -> float",
    "SelfConsumptionStrategy": "()",
    "TOUOptimizedStrategy": "(peak_hours: list[tuple[int, int]] | None = None, *, tariff: TariffConfig | None = None) -> None",
    "PeakShavingStrategy": "(import_limit_kw: float) -> None",
    "DispatchTariffPeriod": "PEAK='peak', OFF_PEAK='off_peak'",
    # --- battery (battery.py) ---
    "Battery": "(config: BatteryConfig, initial_soc_kwh: float | None = None, min_soc_fraction: float | None = None, max_soc_fraction: float | None = None, charge_efficiency: float | None = None, discharge_efficiency: float | None = None) -> None",
    "BatteryConfig": "dataclass[eq, frozen, match_args] (capacity_kwh: float, max_charge_kw: float = 2.5, max_discharge_kw: float = 2.5, name: str = '', dispatch_strategy: SelfConsumptionStrategyConfig | TOUOptimizedStrategyConfig | PeakShavingStrategyConfig = SelfConsumptionStrategyConfig(strategy_type='self_consumption'), grid_charging: GridChargeConfig | None = None, min_soc_fraction: float = 0.1, max_soc_fraction: float = 0.9, charge_efficiency: float = 0.975, discharge_efficiency: float = 0.975, system_age_years: float = 0.0, calendar_fade_rate_per_year: float = 0.02, cycle_fade_per_equivalent_full_cycle: float = 5e-05, soh_floor: float = 0.5, soh: float | None = None, event_discharge: tuple[EventDischargeWindow, ...] = (), site_export_limit_kw: float | None = None) -> None",
    "compute_soh": "(system_age_years: float, cumulative_throughput_kwh: float, usable_capacity_kwh: float, params: BatteryConfig) -> float",
    # --- flow (flow.py) ---
    "EnergyFlowResult": "dataclass[eq, frozen, match_args] (generation: float, demand: float, self_consumption: float, battery_charge: float, battery_discharge: float, grid_export: float, grid_import: float, battery_soc: float, grid_charge: float = 0.0, battery_export: float = 0.0) -> None",
    "simulate_timestep": "(generation_kw: float, demand_kw: float, battery: Battery | None, timestep_minutes: float, timestamp: datetime | None = None, strategy: DispatchStrategy | None = None, *, tariff: TariffConfig | None = None, useful_charge_ceiling_kwh: float | None = None) -> EnergyFlowResult",
    "validate_energy_balance": "(result: EnergyFlowResult, tolerance: float = 0.001) -> bool",
    "calculate_self_consumption": "(generation: Series, demand: Series) -> Series",
    "calculate_excess_pv": "(generation: Series, demand: Series) -> Series",
    "calculate_shortfall": "(generation: Series, demand: Series) -> Series",
    # --- tariff (tariff.py) ---
    "TariffConfig": "dataclass[eq, frozen, match_args] (periods: tuple[TariffPeriod, ...], name: str = '') -> None",
    "TariffPeriod": "dataclass[eq, frozen, match_args] (start_time: str, end_time: str, rate_per_kwh: float, name: str = '') -> None",
    "calculate_bill": "(energy_kwh: Series, tariff: TariffConfig) -> float",
    "FlatRateTariff": "(rate_per_kwh: float, name: str = '') -> TariffConfig",
    # --- seg (seg.py) ---
    "SEGTariff": "dataclass[eq, frozen, match_args] (name: str, rate_pence_per_kwh: float) -> None",
    "resolve_seg_tariff": "(name: str) -> SEGTariff",
    "calculate_seg_revenue": "(export_kwh: float, tariff: SEGTariff) -> float",
    "SEG_PRESETS": "dict {'Octopus': SEGTariff, 'British Gas': SEGTariff, 'EDF': SEGTariff, 'E.ON': SEGTariff, 'Scottish Power': SEGTariff, 'OVO': SEGTariff}",
    # --- event_schedule (event_schedule.py) ---
    "EventWindow": "dataclass[eq, frozen, match_args] (months: tuple[int, ...], weekdays: tuple[int, ...], hours: tuple[int, ...], events_per_year: int, event_hours: float) -> None",
    "DEFAULT_EVENT_WINDOWS": "tuple [EventWindow]",
    # --- gridservices (gridservices.py) ---
    "GridServicesRateBand": "dataclass[eq, frozen, match_args] (availability_gbp_per_kw_per_event: float, utilisation_gbp_per_mwh: float, provenance: str = '', flat_gbp_per_kw_per_year: float = 0.0) -> None",
    "GridServicesRateBands": "dataclass[eq, frozen, match_args] (low: GridServicesRateBand, central: GridServicesRateBand, high: GridServicesRateBand) -> None",
    "resolve_grid_services_rate_band": "(band: GridServicesBand) -> GridServicesRateBand",
    "GridServicesEventsConfig": "dataclass[eq, frozen, match_args] (band: GridServicesBand = <GridServicesBand.CENTRAL: 'central'>, event_windows: tuple[EventWindow, ...] = (EventWindow(months=(11, 12, 1, 2), weekdays=(0, 1, 2, 3, 4), hours=(16, 17, 18), events_per_year=12, event_hours=3.0),), aggregator_share: float = 0.25, utilisation_factor: float = 0.6, availability_gbp_per_kw_per_event: float | None = None, utilisation_gbp_per_mwh: float | None = None, delivery_baseline: str = 'operational', participation: EventParticipation = <EventParticipation.OBSERVED: 'observed'>, event_day_seed: int = 0, site_export_limit_kw: float | None = None, declared_kw_per_home: float | None = None, grace_factor: float | None = None, penalisation_multiplier: float | None = None) -> None",
    "GridServicesAtEvents": "dataclass[eq, frozen, match_args] (annual_income_gbp: float, per_window_avail_kw: tuple[float, ...], per_window_income_gbp: tuple[float, ...], per_window_avail_p50_kw: tuple[float, ...], per_window_avail_p90_kw: tuple[float, ...], per_window_displaced_self_use_kwh_per_event: tuple[float, ...], per_window_displaced_import_gbp_per_year: tuple[float, ...], per_window_battery_export_kwh_per_event: tuple[float, ...]) -> None",
    "compute_fleet_spare_capacity_kw": "(fleet_results: FleetResults, windows: tuple[EventWindow, ...], delivery_baseline: str = 'operational') -> tuple[float, ...]",
    "compute_grid_services_at_events": "(fleet_results: FleetResults, cfg: GridServicesEventsConfig) -> GridServicesAtEvents",
    "GRID_SERVICES_RATE_BANDS": "GridServicesRateBands",
    "GridServicesBand": "LOW='low', CENTRAL='central', HIGH='high'",
    "NoGridServices": "dataclass[eq, frozen] () -> None",
    "FlatGridServices": "dataclass[eq, frozen, match_args] (income_per_kw_per_year_gbp: float) -> None",
    # --- community (community.py) ---
    "CommunityConfig": "dataclass[eq, frozen] (*, community_battery: BatteryConfig | None = None, billing: CommunityBillingConfig | None = None) -> None",
    "CommunityBillingConfig": "dataclass[eq, frozen, match_args] (tariff: TariffConfig | None = None, seg_rate_pence_per_kwh: float | None = None) -> None",
    "CommunityResults": "dataclass[eq, frozen, match_args] (grid_import: Series, grid_export: Series, battery_charge: Series, battery_discharge: Series, battery_soc: Series, fleet_results: FleetResults, sharing_mode: Literal['p2p', 'community_battery'], baseline_net_cost_gbp: float | None = None, community_net_cost_gbp: float | None = None, community_savings_gbp: float | None = None) -> None",
    "simulate_community": "(fleet_results: FleetResults, config: CommunityConfig, *, validate_balance: bool = True) -> CommunityResults",
    "validate_community_balance": "(fleet_results: FleetResults, community_results: CommunityResults, tolerance: float = 0.001) -> bool",
    # --- pv (pv.py) ---
    "PVConfig": "dataclass[eq, frozen, match_args] (capacity_kw: float, azimuth: float = 180.0, tilt: float = 35.0, name: str = '', module_efficiency: float | None = None, temperature_coefficient: float | None = None, custom_module_params: dict[str, float] | None = None, inverter_efficiency: float = 0.96, inverter_capacity_kw: float | None = None, custom_inverter_params: dict[str, float] | None = None, system_age_years: float = 0.0, degradation_rate_per_year: float = 0.005, system_losses: float = 0.14075660688264469) -> None",
    "simulate_pv_output": "(config: PVConfig, location: Location, weather_data: DataFrame) -> Series",
    "create_model_chain": "(config: PVConfig, location: Location) -> ModelChain",
    "create_pv_system": "(config: PVConfig) -> PVSystem",
    "calculate_degradation_factor": "(system_age_years: float, degradation_rate_per_year: float = 0.005) -> float",
    "interpolate_to_minute_resolution": "(hourly_power: Series) -> Series",
    # --- weather (weather.py) ---
    "WeatherCache": "(cache_dir: Path | None = None) -> None",
    "WeatherProvider": "(*args, **kwargs)",
    "PvgisTmy": "dataclass[eq, frozen, match_args] (cache: WeatherCache | None) -> None",
    "PrefetchedWeather": "dataclass[frozen, match_args] (frames: Mapping[Location, DataFrame]) -> None",
    # --- load (load.py) ---
    "LoadConfig": "dataclass[eq, frozen, match_args] (annual_consumption_kwh: float | None = None, household_occupants: int = 3, name: str = '', use_stochastic: bool = True, seed: int | None = None) -> None",
    "OFGEM_TDCV_BY_OCCUPANTS": "dict {1: float, 2: float, 3: float, 4: float, 5: float}",
    "ELEXON_PROFILE_CLASS_1": "list [float × 48]",
    "SEASONAL_FACTORS": "dict {1: float, 2: float, 3: float, 4: float, 5: float, 6: float, 7: float, 8: float, 9: float, 10: float, 11: float, 12: float}",
    # --- location (location.py) ---
    "Location": "dataclass[eq, frozen, match_args] (latitude: float, longitude: float, timezone: str = 'Europe/London', altitude: float = 0.0, name: str = '') -> None",
    # --- errors (errors.py) ---
    "ConfigurationError": "(*args: object) -> None",
}

FROZEN_SET: frozenset[str] = frozenset(FROZEN_SURFACE)


def test_all_equals_frozen_set() -> None:
    """__all__ lists exactly FROZEN_SURFACE's names; the message names each name only one of them lists.

    A set comparison needs no count, because importing the package refuses a name
    __all__ lists twice (test_importing_the_package_refuses_tables_that_disagree).
    """
    actual = set(solar_challenge.__all__)
    diff = actual.symmetric_difference(FROZEN_SET)
    assert actual == FROZEN_SET, (
        f"__all__ has drifted from FROZEN_SET.  "
        f"Symmetric difference: {sorted(diff)}"
    )


def test_all_has_no_cli_names() -> None:
    """No name of __all__ is get_cli_app or starts with cli or web: the CLI and the web app ship unfrozen."""
    cli_names = [
        name
        for name in solar_challenge.__all__
        if name == "get_cli_app" or name.startswith(("cli", "web"))
    ]
    assert not cli_names, (
        f"__all__ lists names of the CLI or the web app, which ship unfrozen: {cli_names}"
    )


# ---------------------------------------------------------------------------
# Every exported name keeps the surface form FROZEN_SURFACE pins
# ---------------------------------------------------------------------------


def test_every_exported_signature_matches_frozen_surface() -> None:
    """Every name in __all__ has the surface form FROZEN_SURFACE pins.

    Fails once, naming each drifted symbol with its frozen and current forms, labelled
    additive or breaking.  A name absent from FROZEN_SURFACE counts as drifted, additive,
    so its current form is printed ready to paste; a pinned name __all__ lacks is listed
    last, breaking, its current form reading (not in __all__).
    """
    drifted = _export_drift(FROZEN_SURFACE)
    assert not drifted, _drift_message("FROZEN_SURFACE", drifted)


# ---------------------------------------------------------------------------
# The classes outside __all__ that the frozen surface names, directly or
# through another such class, each with its frozen surface form
#
# A consumer needs them to use exported names: a ScenarioConfig is built from a
# SimulationWindow and HomeConfigs, and FleetResults.per_home_results holds
# SimulationResults.  Each key is the path below solar_challenge of the module
# that defines the class, then its qualified name, e.g. 'home.HomeConfig', in
# path order; each value is the class's surface_form, on one line.
# FROZEN_MEMBERS pins their members.  A class leaves this table when it joins
# __all__.
# ---------------------------------------------------------------------------
FROZEN_CLOSURE: dict[str, str] = {
    "battery.SocEnvelope": "dataclass[eq, frozen, match_args] (effective_capacity_kwh: float, min_soc_kwh: float, max_soc_kwh: float) -> None",
    "demand.LoadKind": "HOUSEHOLD='household', HEAT_PUMP='heat_pump', EV='ev'",
    "dispatch.EventDischargeWindow": "dataclass[eq, frozen, match_args] (days: tuple[date, ...], hours: tuple[int, ...]) -> None",
    "dispatch.GridChargeConfig": "dataclass[eq, frozen, match_args] (target_soc_fraction: float = 0.9, forecast: Literal['pv_blind', 'trailing_14_days', 'perfect_foresight'] = 'pv_blind') -> None",
    "dispatch.PeakShavingStrategyConfig": "dataclass[eq, frozen, match_args] (import_limit_kw: float) -> None",
    "dispatch.SelfConsumptionStrategyConfig": "dataclass[eq, frozen] () -> None",
    "dispatch.TOUOptimizedStrategyConfig": "dataclass[eq, frozen, match_args] (peak_hours: tuple[tuple[int, int], ...] | None = None) -> None",
    "ev.EVChargerType": "SLOW='3.6kW', FAST='7kW', RAPID='22kW'",
    "ev.EVConfig": "dataclass[eq, frozen, match_args] (charger_type: EVChargerType, arrival_hour: int = 18, departure_hour: int = 7, required_charge_kwh: float = 35.0, smart_charging_mode: SmartChargingMode = <SmartChargingMode.NONE: 'none'>, name: str = '') -> None",
    "ev.SmartChargingMode": "NONE='none', SOLAR='solar', OFF_PEAK='off_peak'",
    "gridservices.EventParticipation": "OBSERVED='observed', DISPATCHED='dispatched'",
    "heat_pump.HeatPumpConfig": "dataclass[eq, frozen, match_args] (heat_pump_type: Literal['ASHP', 'GSHP'], thermal_capacity_kw: float = 8.0, annual_heat_demand_kwh: float = 8000.0, name: str = '') -> None",
    "home.HomeConfig": "dataclass[eq, frozen, match_args] (pv_config: PVConfig, load_config: LoadConfig, battery_config: BatteryConfig | None = None, heat_pump_config: HeatPumpConfig | None = None, ev_config: EVConfig | None = None, location: Location = Location(latitude=51.45, longitude=-2.58, timezone='Europe/London', altitude=11.0, name='Bristol, UK'), name: str = '', tariff_config: TariffConfig | None = None, seg_tariff: SEGTariff | None = None) -> None",
    "home.RunPricing": "dataclass[eq, frozen, match_args] (import_tariff_mean_rate_gbp_per_kwh: float | None, seg_rate_pence_per_kwh: float | None) -> None",
    "home.SimulationResults": "dataclass[eq, frozen, match_args] (generation: Series, demand: Series, self_consumption: Series, battery_charge: Series, battery_discharge: Series, battery_soc: Series, grid_import: Series, grid_export: Series, import_cost: Series, export_revenue: Series, tariff_rate: Series, strategy_name: str = 'self_consumption', grid_charge_cost: Series | None = None, grid_charge: Series | None = None, pricing: RunPricing | None = None, grid_charge_forecast: Literal['pv_blind', 'trailing_14_days', 'perfect_foresight'] | None = None, additional_loads: Mapping[LoadKind, Series] = <factory>, battery_export: Series | None = None) -> None",
    "timebase.LocalDay": "dataclass[frozen, match_args] (date: date, rows: DatetimeIndex) -> None",
    "timebase.SimulationWindow": "dataclass[eq, frozen, match_args] (first_day: date, last_day: date, cadence: timedelta, timezone: str | None = None) -> None",
}

_SUBMODULE_PREFIX = f"{solar_challenge.__name__}."


@functools.cache
def _closure_classes() -> Mapping[str, type]:
    """The classes outside __all__ that the frozen surface names, directly or through another such class, by path in path order.

    They are the signature_closure, within solar_challenge, of every object in __all__.
    The modules it reads are fixed for the run, so it is computed once and handed out
    read-only; the drift report's tests make their scratch edits through scratch_edit,
    which computes it first.
    """
    exported = [getattr(solar_challenge, name) for name in solar_challenge.__all__]
    by_path = {
        f"{cls.__module__.removeprefix(_SUBMODULE_PREFIX)}.{cls.__qualname__}": cls
        for cls in signature_closure(exported, solar_challenge.__name__)
    }
    return types.MappingProxyType(dict(sorted(by_path.items())))


def test_every_class_the_frozen_surface_names_matches_frozen_closure() -> None:
    """Each class outside __all__ that the frozen surface names has the surface form FROZEN_CLOSURE pins.

    Fails once, naming each drifted class with its frozen and current forms, labelled
    additive or breaking, in path order.  A class a pinned form newly names counts as
    drifted, additive, so its current form is printed ready to paste; a pinned class no
    form names any longer is listed last, breaking, its current form reading (not named
    by the frozen surface).
    """
    drifted = _closure_drift(FROZEN_CLOSURE)
    assert not drifted, _drift_message("FROZEN_CLOSURE", drifted)


# ---------------------------------------------------------------------------
# Each pinned class's public members, with their frozen forms
#
# A pinned class is an exported class or a FROZEN_CLOSURE class.  Keys are the
# pinned classes' paths below solar_challenge, then member names: exported
# classes first, in __all__ order, then closure classes in path order, and
# members in the order member_forms lists them, the order a failure lists
# drifted members in.  Each value is the member's form as member_forms spells
# it (tests/_surface_forms.py).  A class with no public member has no entry.
# Each value stays on one line, so the current form a failure prints pastes in
# verbatim.
# ---------------------------------------------------------------------------
FROZEN_MEMBERS: dict[str, dict[str, str]] = {
    # --- signature-closure types ---
    "SummaryStatistics": {
        "simulation_days": "property (self) -> int",
        "total_pv_charge_kwh": "property (self) -> float",
        "total_direct_self_consumption_kwh": "property (self) -> float",
        "total_grid_to_demand_kwh": "property (self) -> float",
        "load_share": "(self, kind: LoadKind) -> float",
    },
    "ScenarioConfig": {
        "is_fleet": "property (self) -> bool",
        "get_location": "(self) -> Location",
        "simulated_homes": "(self) -> tuple[HomeConfig, ...]",
        "map_homes": "(self, transform: Callable[[HomeConfig], HomeConfig]) -> ScenarioConfig",
        "window": "(self) -> SimulationWindow",
        "with_window": "(self, *, first_day: date | None = None, last_day: date | None = None) -> ScenarioConfig",
        "simulation_bounds": "(self) -> tuple[Timestamp, Timestamp]",
    },
    "FleetConfig": {
        "create_uniform": "classmethod (cls, n_homes: int, pv_config: PVConfig, load_config: LoadConfig, battery_config: BatteryConfig | None = None, location: Location = Location(latitude=51.45, longitude=-2.58, timezone='Europe/London', altitude=11.0, name='Bristol, UK'), name: str = '', *, seed: int | None = None) -> FleetConfig",
        "create_heterogeneous": "classmethod (cls, pv_capacities_kw: list[float], battery_capacities_kwh: list[float | None], annual_consumptions_kwh: list[float], location: Location = Location(latitude=51.45, longitude=-2.58, timezone='Europe/London', altitude=11.0, name='Bristol, UK'), name: str = '', *, seed: int | None = None) -> FleetConfig",
    },
    "FleetResults": {
        "get_aggregate_series": "(self, series_name: str) -> Series",
        "total_generation": "property (self) -> Series",
        "total_demand": "property (self) -> Series",
        "total_grid_import": "property (self) -> Series",
        "total_grid_export": "property (self) -> Series",
        "total_self_consumption": "property (self) -> Series",
        "to_aggregate_dataframe": "(self) -> DataFrame",
    },
    # --- fleet execution (fleet.py) ---
    "FleetRunner": {
        "simulate": "(self, fleet: FleetConfig, start_date: Timestamp, end_date: Timestamp, *, progress: Callable[[int, int], None] | None = None) -> FleetResults",
        "simulate_each": "(self, fleets: Sequence[FleetConfig], start_date: Timestamp, end_date: Timestamp, *, progress: Callable[[int, int], None] | None = None) -> Iterator[tuple[int, FleetResults]]",
        "simulate_home": "(self, home: HomeConfig, start_date: Timestamp, end_date: Timestamp) -> SimulationResults",
    },
    "FleetSimulator": {
        "simulate": "(self, fleet: FleetConfig, start_date: Timestamp, end_date: Timestamp, *, progress: Callable[[int, int], None] | None = None) -> FleetResults",
        "simulate_each": "(self, fleets: Sequence[FleetConfig], start_date: Timestamp, end_date: Timestamp, *, progress: Callable[[int, int], None] | None = None) -> Iterator[tuple[int, FleetResults]]",
        "simulate_home": "(self, home: HomeConfig, start_date: Timestamp, end_date: Timestamp) -> SimulationResults",
    },
    # --- dispatch (dispatch.py) ---
    "DispatchStrategy": {
        "name": "abstract property (self) -> str",
        "charges_from_the_grid": "property (self) -> bool",
        "decide_action": "abstract (self, timestamp: datetime, generation_kw: float, demand_kw: float, battery_soc_kwh: float, battery_capacity_kwh: float, timestep_minutes: float, *, grid_charge_ctx: GridChargeContext | None = None) -> DispatchDecision",
    },
    "SelfConsumptionStrategy": {
        "name": "property (self) -> str",
        "charges_from_the_grid": "property (self) -> bool",
        "decide_action": "(self, timestamp: datetime, generation_kw: float, demand_kw: float, battery_soc_kwh: float, battery_capacity_kwh: float, timestep_minutes: float, *, grid_charge_ctx: GridChargeContext | None = None) -> DispatchDecision",
    },
    "TOUOptimizedStrategy": {
        "name": "property (self) -> str",
        "charges_from_the_grid": "property (self) -> bool",
        "decide_action": "(self, timestamp: datetime, generation_kw: float, demand_kw: float, battery_soc_kwh: float, battery_capacity_kwh: float, timestep_minutes: float, *, grid_charge_ctx: GridChargeContext | None = None) -> DispatchDecision",
    },
    "PeakShavingStrategy": {
        "name": "property (self) -> str",
        "charges_from_the_grid": "property (self) -> bool",
        "decide_action": "(self, timestamp: datetime, generation_kw: float, demand_kw: float, battery_soc_kwh: float, battery_capacity_kwh: float, timestep_minutes: float, *, grid_charge_ctx: GridChargeContext | None = None) -> DispatchDecision",
    },
    # --- battery (battery.py) ---
    "Battery": {
        "config": "property[settable] (self) -> BatteryConfig",
        "min_soc_fraction": "property[settable] (self) -> float",
        "max_soc_fraction": "property[settable] (self) -> float",
        "charge_efficiency": "property[settable] (self) -> float",
        "discharge_efficiency": "property[settable] (self) -> float",
        "soh": "property (self) -> float",
        "soc_envelope": "property (self) -> SocEnvelope",
        "effective_capacity_kwh": "property (self) -> float",
        "soc_kwh": "property (self) -> float",
        "soc_fraction": "property (self) -> float",
        "min_soc_kwh": "property (self) -> float",
        "max_soc_kwh": "property (self) -> float",
        "grid_charge_target_kwh": "property (self) -> float | None",
        "usable_capacity_kwh": "property (self) -> float",
        "available_charge_capacity_kwh": "property (self) -> float",
        "available_discharge_capacity_kwh": "property (self) -> float",
        "max_charge_kw": "property (self) -> float",
        "max_discharge_kw": "property (self) -> float",
        "site_export_limit_kw": "property (self) -> float | None",
        "charge": "(self, power_kw: float, duration_minutes: float) -> float",
        "discharge": "(self, power_kw: float, duration_minutes: float) -> float",
    },
    "BatteryConfig": {
        "nominal_usable_capacity_kwh": "property (self) -> float",
        "resolved_soh": "property (self) -> float",
        "soc_envelope": "(self) -> SocEnvelope",
        "with_round_trip": "(self, round_trip_efficiency: float) -> BatteryConfig",
        "default_5kwh": "classmethod (cls) -> BatteryConfig",
    },
    # --- tariff (tariff.py) ---
    "TariffConfig": {
        "peak_rate": "cached_property (self) -> float",
        "cheap_minutes_of_day": "cached_property (self) -> frozenset[int]",
        "get_rate": "(self, timestamp: datetime) -> float",
        "rates_for": "(self, index: DatetimeIndex) -> ndarray",
        "is_cheap_at": "(self, timestamp: datetime) -> bool",
        "flat_rate": "classmethod (cls, rate_per_kwh: float, name: str = '') -> TariffConfig",
        "economy_7": "classmethod (cls, off_peak_rate: float = 0.13, peak_rate: float = 0.35, off_peak_start: str = '00:30', off_peak_end: str = '07:30') -> TariffConfig",
        "economy_10": "classmethod (cls, off_peak_rate: float = 0.13, peak_rate: float = 0.35, night_start: str = '00:00', night_end: str = '05:00', afternoon_start: str = '13:00', afternoon_end: str = '16:00', evening_start: str = '20:00', evening_end: str = '22:00') -> TariffConfig",
    },
    "TariffPeriod": {
        "get_start_time": "(self) -> time",
        "get_end_time": "(self) -> time",
        "matches_time": "(self, timestamp: datetime) -> bool",
    },
    # --- event_schedule (event_schedule.py) ---
    "EventWindow": {
        "mask": "(self, index: DatetimeIndex) -> Series",
    },
    # --- gridservices (gridservices.py) ---
    "GridServicesRateBands": {
        "resolve": "(self, band: GridServicesBand) -> GridServicesRateBand",
    },
    "GridServicesEventsConfig": {
        "annual_income_gbp": "(self, fleet_results: FleetResults) -> float",
    },
    "GridServicesBand": {
        "parse": "classmethod (cls, value: object, *, what: str) -> GridServicesBand",
    },
    "NoGridServices": {
        "annual_income_gbp": "(self, fleet_results: FleetResults) -> float",
    },
    "FlatGridServices": {
        "annual_income_gbp": "(self, fleet_results: FleetResults) -> float",
    },
    # --- community (community.py) ---
    "CommunityConfig": {
        "sharing_mode": "property (self) -> Literal['p2p', 'community_battery']",
    },
    # --- pv (pv.py) ---
    "PVConfig": {
        "effective_inverter_capacity_kw": "property (self) -> float",
        "default_4kw": "classmethod (cls) -> PVConfig",
    },
    # --- weather (weather.py) ---
    "WeatherCache": {
        "cache_dir": "attribute Path",
        "get": "(self, prefix: str, location: Location, start_date: Timestamp | None = None, end_date: Timestamp | None = None) -> DataFrame | None",
        "put": "(self, data: DataFrame, prefix: str, location: Location, start_date: Timestamp | None = None, end_date: Timestamp | None = None) -> None",
        "clear": "(self) -> int",
        "invalidate": "(self, prefix: str, location: Location, start_date: Timestamp | None = None, end_date: Timestamp | None = None) -> bool",
    },
    "WeatherProvider": {
        "get": "(self, location: Location) -> DataFrame",
    },
    "PvgisTmy": {
        "get": "(self, location: Location) -> DataFrame",
    },
    "PrefetchedWeather": {
        "get": "(self, location: Location) -> DataFrame",
        "fetch": "classmethod (cls, weather: WeatherProvider, locations: Iterable[Location]) -> PrefetchedWeather",
    },
    # --- load (load.py) ---
    "LoadConfig": {
        "get_annual_consumption": "(self) -> float",
    },
    # --- location (location.py) ---
    "Location": {
        "BRISTOL_LAT": "float",
        "BRISTOL_LON": "float",
        "BRISTOL_ALT": "float",
        "bristol": "classmethod (cls) -> Location",
    },
    # --- errors (errors.py) ---
    "ConfigurationError": {
        "must_be": "classmethod (cls, field: str, requirement: str, *, got: object) -> typing.Self",
    },
    # --- classes outside __all__ (FROZEN_CLOSURE) ---
    "battery.SocEnvelope": {
        "target_kwh": "(self, fraction: float) -> float",
    },
    "dispatch.PeakShavingStrategyConfig": {
        "strategy_type": "attribute Literal['peak_shaving']",
    },
    "dispatch.SelfConsumptionStrategyConfig": {
        "strategy_type": "attribute Literal['self_consumption']",
    },
    "dispatch.TOUOptimizedStrategyConfig": {
        "strategy_type": "attribute Literal['tou_optimized']",
    },
    "demand.LoadKind": {
        "column": "property (self) -> str",
        "energy_column": "property (self) -> str",
        "label": "property (self) -> str",
        "parse": "classmethod (cls, value: object) -> LoadKind",
    },
    "ev.EVChargerType": {
        "parse": "classmethod (cls, value: object, *, field: str) -> EVChargerType",
        "power_kw": "property (self) -> float",
    },
    "ev.EVConfig": {
        "get_charger_power_kw": "(self) -> float",
        "get_available_charging_hours": "(self) -> float",
    },
    "ev.SmartChargingMode": {
        "parse": "classmethod (cls, value: object, *, field: str) -> SmartChargingMode",
    },
    "gridservices.EventParticipation": {
        "parse": "classmethod (cls, value: object, *, what: str) -> EventParticipation",
    },
    "heat_pump.HeatPumpConfig": {
        "default_ashp": "classmethod (cls) -> HeatPumpConfig",
        "default_gshp": "classmethod (cls) -> HeatPumpConfig",
    },
    "home.SimulationResults": {
        "loads": "property (self) -> Mapping[LoadKind, Series]",
        "window": "property (self) -> SimulationWindow",
        "per_step_amounts": "(self) -> DataFrame",
        "total_amounts": "(self) -> dict[str, float]",
        "to_dataframe": "(self) -> DataFrame",
        "from_dataframe": "classmethod (cls, frame: DataFrame, *, strategy_name: str, grid_charge_forecast: Literal['pv_blind', 'trailing_14_days', 'perfect_foresight'] | None = None) -> SimulationResults",
    },
    "timebase.LocalDay": {
        "minute_of_day": "(self) -> ndarray",
        "instant": "(self, minute_of_day: int) -> Timestamp",
    },
    "timebase.SimulationWindow": {
        "of_index": "classmethod (cls, index: Index) -> SimulationWindow",
        "days": "property (self) -> int",
        "year_days": "property (self) -> float",
        "annualisation_scale": "property (self) -> float",
        "extrapolated": "property (self) -> bool",
        "step_hours": "property (self) -> float",
        "step_minutes": "property (self) -> float",
        "row_energy_kwh": "(self, power_kw: Series) -> Series",
        "energy_kwh": "(self, power_kw: Series) -> float",
        "rows": "(self) -> DatetimeIndex",
        "local_days": "(self) -> Iterator[LocalDay]",
    },
}


def _exported_classes() -> dict[str, type]:
    """The class-valued names of solar_challenge.__all__, in __all__ order."""
    exported = {name: getattr(solar_challenge, name) for name in solar_challenge.__all__}
    return {name: obj for name, obj in exported.items() if inspect.isclass(obj)}


def _pinned_classes() -> dict[str, type]:
    """Each pinned class by its path below solar_challenge: the exported classes by export name, in __all__ order, then the classes outside __all__ that the frozen surface names, in path order."""
    return {**_exported_classes(), **_closure_classes()}


_Held = typing.TypeVar("_Held")


def _by_member_path(by_class: Mapping[str, Mapping[str, _Held]]) -> dict[str, _Held]:
    """Flatten *by_class*, keyed by class path then member name, to {"path.member": held}, a path built for display and comparison, never split."""
    return {
        f"{class_path}.{member}": held
        for class_path, by_member in by_class.items()
        for member, held in by_member.items()
    }


def test_every_pinned_class_member_matches_frozen_members() -> None:
    """Every pinned class's public members have the forms FROZEN_MEMBERS pins.

    Fails once, naming each added, changed or removed member with its frozen and current
    forms, labelled additive or breaking, in pinned-class order and, within a class, the
    order member_forms lists its members, removed members last.  An added member is
    additive, its current form printed ready to paste; a removed member is breaking, its
    current form reading (removed).
    """
    drifted = _member_drift(_by_member_path(FROZEN_MEMBERS))
    assert not drifted, _drift_message("FROZEN_MEMBERS", drifted)


# ---------------------------------------------------------------------------
# The __call__ each pinned class's own body defines, with its frozen form
#
# A consumer implements a callable Protocol such as HomeSimulator by its
# __call__, which neither lock above spells: surface_form spells the Protocol
# '(*args, **kwargs)', and member_forms skips dunders.  Keys are pinned-class
# paths, in _pinned_classes order; each value is the __call__'s surface_form,
# on one line.
# ---------------------------------------------------------------------------
FROZEN_CALLS: dict[str, str] = {
    "HomeSimulator": "(self, config: HomeConfig, start_date: Timestamp, end_date: Timestamp, *, weather: WeatherProvider) -> SimulationResults",
}


def test_every_pinned_class_call_matches_frozen_calls() -> None:
    """Every pinned class whose own body defines __call__ has the form FROZEN_CALLS pins for it.

    Fails once, naming each drifted class path with its frozen and current __call__
    forms, labelled additive or breaking; a pinned path whose class no longer defines a
    __call__ of its own is listed last, breaking.
    """
    drifted = _call_drift(FROZEN_CALLS)
    assert not drifted, _drift_message("FROZEN_CALLS", drifted)


_STDLIB_BASES: tuple[type, ...] = (
    object, abc.ABC, enum.Enum, enum.ReprEnum, enum.StrEnum, str, typing.Protocol, typing.Generic, BaseException, Exception, ValueError
)


def test_pinned_classes_inherit_only_from_pinned_classes() -> None:
    """A pinned class's bases are pinned classes or _STDLIB_BASES.

    FROZEN_MEMBERS pins a member under the pinned class whose own body defines it.
    """
    classes = _pinned_classes()
    pinned = set(classes.values())
    foreign_bases = [
        f"{path} <- {base.__module__}.{base.__qualname__}"
        for path, cls in classes.items()
        for base in cls.__mro__[1:]
        if base not in pinned and base not in _STDLIB_BASES
    ]
    assert not foreign_bases, (
        "Pinned classes, those exported or outside __all__ and named by the frozen "
        f"surface, inherit from classes that are neither: {foreign_bases}. "
        "member_forms reads each class's own body, so a public member defined on such a "
        "base escapes FROZEN_MEMBERS. Export the base, move its public members into the "
        "pinned class, or widen the member lock."
    )


# ---------------------------------------------------------------------------
# The writes to self under a computed name that a reviewer has checked
#
# undeclared_attributes and unset_attributes cannot tell which names a write to
# self under a computed name sets, so they refuse one unless it is reviewed
# here.  Keys are pinned-class paths, then each write's text exactly as their
# TypeError prints it, ready to paste; each value is the reviewed reason that
# every name the write sets is declared.  A new such write, in a new pinned
# class or an old one, trips the lock until someone reviews it.  An entry its
# class no longer makes raises ValueError, so drop the entry then.
# ---------------------------------------------------------------------------
REVIEWED_COMPUTED_NAME_WRITES: dict[str, dict[str, str]] = {
    "home.SimulationResults": {
        "object.__setattr__(self, name, series.rename(column))": "__post_init__ draws name from _series_columns(), which reads dataclasses.fields, so each name is a declared field by construction",
    },
}


def test_pinned_classes_declare_the_public_attributes_they_set_on_self() -> None:
    """A pinned class declares in a class body each public attribute its __init__ or __post_init__ sets on self, and sets there each one its body only declares.

    member_forms reads class bodies, so FROZEN_MEMBERS pins an instance attribute only
    once its class body declares it, e.g. `cache_dir: Path`; and a declaration that no
    __init__ or __post_init__ sets would pin a name that instances lack.

    A known gap: undeclared_attributes reads only __init__ and __post_init__, so an
    undeclared public attribute that only another method sets on self, such as a cache
    filled on first use, passes this guard though FROZEN_MEMBERS cannot pin it.
    """
    classes = _pinned_classes()
    undeclared = [
        f"{path}.{attribute}"
        for path, cls in classes.items()
        for attribute in sorted(
            undeclared_attributes(cls, reviewed=REVIEWED_COMPUTED_NAME_WRITES.get(path, {}))
        )
    ]
    unset = [
        f"{path}.{attribute}"
        for path, cls in classes.items()
        for attribute in sorted(
            unset_attributes(cls, reviewed=REVIEWED_COMPUTED_NAME_WRITES.get(path, {}))
        )
    ]
    assert not undeclared and not unset, (
        f"Public attributes set on self that no class body declares: {undeclared}. "
        "Attributes a class body declares that no __init__ or __post_init__ sets on "
        f"self: {unset}. "
        "member_forms reads class bodies, so FROZEN_MEMBERS cannot pin an attribute "
        "that is only set on self. Declare each such attribute in its class body, e.g. "
        "`cache_dir: Path`, then add its FROZEN_MEMBERS entry and its release note, "
        "docs/unreleased/domain-library-consumption/<task id>.md, or make it private; and set "
        "each declared attribute in __init__ or __post_init__, or drop its declaration."
    )


def test_reviewed_computed_name_writes_name_only_pinned_classes() -> None:
    """Sync guard: every key of REVIEWED_COMPUTED_NAME_WRITES is a pinned class's path.

    The lock test passes each pinned class only its own entry, so an entry under any
    other path, stale or misspelled, would be read by nothing.
    """
    stale = REVIEWED_COMPUTED_NAME_WRITES.keys() - _pinned_classes().keys()
    assert not stale, (
        "REVIEWED_COMPUTED_NAME_WRITES names paths that are no pinned class's "
        f"(stale/misspelled?): {sorted(stale)}"
    )


# ---------------------------------------------------------------------------
# The pinned dataclasses not frozen yet, each with the task that freezes it
#
# Keys are pinned-class paths, as _pinned_classes() spells them; each value is
# the task that freezes the class.  An entry whose class is frozen, is no
# pinned dataclass, or is misspelled fails the guard, so drop the entry then.
# ---------------------------------------------------------------------------
UNFROZEN_PINNED_DATACLASSES: dict[str, str] = {}


def test_every_pinned_dataclass_is_frozen() -> None:
    """Every pinned dataclass is frozen but those UNFROZEN_PINNED_DATACLASSES names, each with the later task that freezes it: review/briefing.yaml's frozen-dataclass convention rests on this test."""
    unfrozen = {
        path
        for path, cls in _pinned_classes().items()
        if dataclasses.is_dataclass(cls) and not is_frozen_dataclass(cls)
    }
    unlisted = sorted(unfrozen - UNFROZEN_PINNED_DATACLASSES.keys())
    stale = sorted(UNFROZEN_PINNED_DATACLASSES.keys() - unfrozen)
    assert not unlisted and not stale, (
        f"Pinned dataclasses that are not frozen: {unlisted}. Freeze each with "
        "@dataclass(frozen=True), add frozen to its kind in FROZEN_SURFACE or "
        "FROZEN_CLOSURE, e.g. 'dataclass[eq, frozen, match_args]', and add its release note, "
        "docs/unreleased/domain-library-consumption/<task id>.md, in the same commit; "
        "or list it in UNFROZEN_PINNED_DATACLASSES with the task that freezes it. "
        "UNFROZEN_PINNED_DATACLASSES entries that name no unfrozen pinned dataclass "
        f"(frozen, no pinned dataclass, or misspelled): {stale}. Drop each."
    )


# ===========================================================================
# The drift report: each path whose current form differs from its frozen one,
# printed with both forms, the current one ready to paste, and labelled
# additive or breaking
# ===========================================================================


@dataclasses.dataclass(frozen=True)
class _Drift:
    """A drifted path's form in the compared table, None if the table has no row for it, its current form, and whether its change from the table's form is additive."""

    baseline: str | None
    current: str
    additive: bool


def _drift_entries(drifted: Mapping[str, _Drift], *, baseline_label: str, absent_baseline: str) -> str:
    """Name each path of *drifted*, each on its own line, then its baseline form under *baseline_label*, its current form and its change, additive or breaking; a path with no baseline form reads *absent_baseline*."""
    labels = (baseline_label, "current", "change")
    width = max(len(label) for label in labels) + 2

    def line(label: str, value: str) -> str:
        return f"\n    {f'{label}:':<{width}}{value}"

    return "".join(
        f"\n  solar_challenge.{path}"
        + line(baseline_label, absent_baseline if drift.baseline is None else drift.baseline)
        + line("current", drift.current)
        + line("change", "additive" if drift.additive else "breaking")
        for path, drift in drifted.items()
    )


def _drift_message(table: str, drifted: Mapping[str, _Drift]) -> str:
    """Name each path of *drifted* with its form in the table named *table*, its current form and its change, additive or breaking, then say what each kind of change needs."""
    symbols = _drift_entries(drifted, baseline_label="frozen", absent_baseline=f"(absent from {table})")
    return (
        f"Surface forms differ from {table}:{symbols}\n"
        "Each change to the frozen public API (review/briefing.yaml) is labelled above. An "
        "additive change needs its release note, docs/unreleased/domain-library-consumption/"
        "<task id>.md ('Changes merged since the last tag', in the 'Tag / release convention' "
        "section of docs/domain-library-consumption.md), landed in the same commit as the "
        f"{table} edit, with an UNRELEASED row in tests/unit/test_public_api_surface.py "
        "naming each changed path and that task. A breaking one lands only with a version "
        "bump under that section "
        "(review/briefing.yaml's frozen-API convention)."
    )


def _drifted(
    baseline: Mapping[str, str],
    current: Mapping[str, str],
    *,
    absent: str,
    is_additive: Callable[[str, str], bool],
) -> dict[str, _Drift]:
    """Map each path whose current form is not its *baseline* one to its _Drift.

    *current*'s paths come first, in its order, then each baseline path *current* lacks,
    whose current form reads *absent*.  A path only *current* holds is additive and one
    only *baseline* holds breaking; a changed path is additive only if
    is_additive(path, its baseline form) holds.
    """

    def additive(path: str) -> bool:
        if path not in baseline:
            return True
        return path in current and is_additive(path, baseline[path])

    missing = [path for path in baseline if path not in current]
    return {
        path: _Drift(baseline.get(path), current.get(path, absent), additive(path))
        for path in [*current, *missing]
        if current.get(path) != baseline.get(path)
    }


# ---------------------------------------------------------------------------
# Each lock's drift from a table: the paths whose live form differs from the
# table's row, the lock's own table or any other table of the same paths
# ---------------------------------------------------------------------------


def _export_drift(table: Mapping[str, str]) -> dict[str, _Drift]:
    """Each name of __all__, or of *table*, whose surface form differs from *table*'s, a table keyed as FROZEN_SURFACE is; a name *table* lists and __all__ lacks reads (not in __all__)."""
    current_forms = {
        name: surface_form(getattr(solar_challenge, name))
        for name in solar_challenge.__all__
    }
    return _drifted(
        table,
        current_forms,
        absent="(not in __all__)",
        is_additive=lambda name, row: is_additive_change(row, getattr(solar_challenge, name)),
    )


def _closure_drift(table: Mapping[str, str]) -> dict[str, _Drift]:
    """Each class outside __all__ that the frozen surface names, or that *table* lists, whose surface form differs from *table*'s, a table keyed as FROZEN_CLOSURE is; a path no form names any longer reads (not named by the frozen surface)."""
    current = {path: surface_form(cls) for path, cls in _closure_classes().items()}
    return _drifted(
        table,
        current,
        absent="(not named by the frozen surface)",
        is_additive=lambda path, row: is_additive_change(row, _closure_classes()[path]),
    )


def _member_drift(table: Mapping[str, str]) -> dict[str, _Drift]:
    """Each pinned class's public member, or member path *table* lists, whose form differs from *table*'s, a table keyed by member path as _by_member_path spells it; a removed member reads (removed)."""
    pinned = _pinned_classes()
    forms_by_class = {path: member_forms(cls) for path, cls in pinned.items()}
    members = _by_member_path(
        {path: {name: (pinned[path], name) for name in forms} for path, forms in forms_by_class.items()}
    )
    return _drifted(
        table,
        _by_member_path(forms_by_class),
        absent="(removed)",
        is_additive=lambda path, row: is_additive_member_change(row, *members[path]),
    )


def _call_drift(table: Mapping[str, str]) -> dict[str, _Drift]:
    """Each pinned class whose own body defines __call__, or class path *table* lists, whose __call__ form differs from *table*'s, a table keyed as FROZEN_CALLS is; a path whose class defines no __call__ of its own reads so."""
    calls = {path: vars(cls)["__call__"] for path, cls in _pinned_classes().items() if "__call__" in vars(cls)}
    return _drifted(
        table,
        {path: surface_form(call) for path, call in calls.items()},
        absent="(no __call__ of its own)",
        is_additive=lambda path, row: is_additive_change(row, calls[path]),
    )


@pytest.fixture
def scratch_edit(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """pytest's monkeypatch, for a test's scratch edits to the package, handed over once _closure_classes() has read the unedited package, whose closure its cache keeps for the rest of the run."""
    _closure_classes()
    return monkeypatch


def _lock_failure(lock: Callable[[], None]) -> str:
    """The message the lock test *lock* fails with."""
    with pytest.raises(AssertionError) as failure:
        lock()
    return str(failure.value)


def _printed_entry(message: str, path: str) -> list[str]:
    """The lines *message* prints for *path*: its path line, then its frozen, current and change lines, each stripped of its indentation, which pytest's assertion rewriting deepens; none if no line names the path."""
    lines = [line.strip() for line in message.splitlines()]
    heading = f"solar_challenge.{path}"
    return lines[lines.index(heading) :][:4] if heading in lines else []


_NOTE_FILE_TRAILER = (
    "docs/unreleased/domain-library-consumption/<task id>.md ('Changes merged since the last "
    "tag', in the 'Tag / release convention' section of docs/domain-library-consumption.md)"
)


def test_a_pinned_signature_that_gains_a_trailing_defaulted_parameter_prints_additive_and_the_note_to_write(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def calculate_degradation_factor(
        system_age_years: float, degradation_rate_per_year: float = 0.005, floor: float = 0.0
    ) -> float: ...

    scratch_edit.setattr(solar_challenge, "calculate_degradation_factor", calculate_degradation_factor)

    message = _lock_failure(test_every_exported_signature_matches_frozen_surface)

    assert _printed_entry(message, "calculate_degradation_factor") == [
        "solar_challenge.calculate_degradation_factor",
        f"frozen:  {FROZEN_SURFACE['calculate_degradation_factor']}",
        "current: (system_age_years: float, degradation_rate_per_year: float = 0.005, floor: float = 0.0) -> float",
        "change:  additive",
    ]
    assert _NOTE_FILE_TRAILER in message


def test_a_pinned_signature_that_loses_a_parameter_prints_breaking_and_that_it_lands_only_with_a_version_bump(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def calculate_degradation_factor(system_age_years: float) -> float: ...

    scratch_edit.setattr(solar_challenge, "calculate_degradation_factor", calculate_degradation_factor)

    message = _lock_failure(test_every_exported_signature_matches_frozen_surface)

    assert _printed_entry(message, "calculate_degradation_factor") == [
        "solar_challenge.calculate_degradation_factor",
        f"frozen:  {FROZEN_SURFACE['calculate_degradation_factor']}",
        "current: (system_age_years: float) -> float",
        "change:  breaking",
    ]
    assert "A breaking one lands only with a version bump under that section" in message


def test_a_name_new_to_all_prints_additive(scratch_edit: pytest.MonkeyPatch) -> None:
    def scratch_name(a: int) -> int: ...

    scratch_edit.setattr(solar_challenge, "__all__", [*solar_challenge.__all__, "scratch_name"])
    scratch_edit.setattr(solar_challenge, "scratch_name", scratch_name, raising=False)

    message = _lock_failure(test_every_exported_signature_matches_frozen_surface)

    assert _printed_entry(message, "scratch_name") == [
        "solar_challenge.scratch_name",
        "frozen:  (absent from FROZEN_SURFACE)",
        "current: (a: int) -> int",
        "change:  additive",
    ]


def test_a_name_removed_from_all_prints_breaking(scratch_edit: pytest.MonkeyPatch) -> None:
    scratch_edit.setattr(
        solar_challenge,
        "__all__",
        [name for name in solar_challenge.__all__ if name != "calculate_degradation_factor"],
    )

    message = _lock_failure(test_every_exported_signature_matches_frozen_surface)

    assert _printed_entry(message, "calculate_degradation_factor") == [
        "solar_challenge.calculate_degradation_factor",
        f"frozen:  {FROZEN_SURFACE['calculate_degradation_factor']}",
        "current: (not in __all__)",
        "change:  breaking",
    ]


def test_a_removed_member_prints_breaking(scratch_edit: pytest.MonkeyPatch) -> None:
    scratch_edit.delattr(solar_challenge.Battery, "soh")

    message = _lock_failure(test_every_pinned_class_member_matches_frozen_members)

    assert _printed_entry(message, "Battery.soh") == [
        "solar_challenge.Battery.soh",
        "frozen:  property (self) -> float",
        "current: (removed)",
        "change:  breaking",
    ]


def test_a_member_that_gains_a_keyword_only_parameter_with_a_default_prints_additive(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def charge(self, power_kw: float, duration_minutes: float, *, cap: float = 1.0) -> float: ...

    scratch_edit.setattr(solar_challenge.Battery, "charge", charge)

    message = _lock_failure(test_every_pinned_class_member_matches_frozen_members)

    assert _printed_entry(message, "Battery.charge") == [
        "solar_challenge.Battery.charge",
        f"frozen:  {FROZEN_MEMBERS['Battery']['charge']}",
        "current: (self, power_kw: float, duration_minutes: float, *, cap: float = 1.0) -> float",
        "change:  additive",
    ]


def test_a_member_with_a_retyped_parameter_prints_breaking(scratch_edit: pytest.MonkeyPatch) -> None:
    def charge(self, power_kw: int, duration_minutes: float) -> float: ...

    scratch_edit.setattr(solar_challenge.Battery, "charge", charge)

    message = _lock_failure(test_every_pinned_class_member_matches_frozen_members)

    assert _printed_entry(message, "Battery.charge") == [
        "solar_challenge.Battery.charge",
        f"frozen:  {FROZEN_MEMBERS['Battery']['charge']}",
        "current: (self, power_kw: int, duration_minutes: float) -> float",
        "change:  breaking",
    ]


def test_a_closure_class_whose_constructor_gains_a_keyword_only_parameter_with_a_default_prints_additive(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def __init__(
        self, effective_capacity_kwh: float, min_soc_kwh: float, max_soc_kwh: float, *, floor_kwh: float = 0.0
    ) -> None: ...

    scratch_edit.setattr(_closure_classes()["battery.SocEnvelope"], "__init__", __init__)

    message = _lock_failure(test_every_class_the_frozen_surface_names_matches_frozen_closure)

    assert _printed_entry(message, "battery.SocEnvelope") == [
        "solar_challenge.battery.SocEnvelope",
        f"frozen:  {FROZEN_CLOSURE['battery.SocEnvelope']}",
        "current: dataclass[eq, frozen, match_args] (effective_capacity_kwh: float, min_soc_kwh: float, max_soc_kwh: float, *, floor_kwh: float = 0.0) -> None",
        "change:  additive",
    ]


def test_a_closure_class_whose_constructor_retypes_a_parameter_prints_breaking(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def __init__(self, effective_capacity_kwh: float, min_soc_kwh: int, max_soc_kwh: float) -> None: ...

    scratch_edit.setattr(_closure_classes()["battery.SocEnvelope"], "__init__", __init__)

    message = _lock_failure(test_every_class_the_frozen_surface_names_matches_frozen_closure)

    assert _printed_entry(message, "battery.SocEnvelope") == [
        "solar_challenge.battery.SocEnvelope",
        f"frozen:  {FROZEN_CLOSURE['battery.SocEnvelope']}",
        "current: dataclass[eq, frozen, match_args] (effective_capacity_kwh: float, min_soc_kwh: int, max_soc_kwh: float) -> None",
        "change:  breaking",
    ]


def test_a_pinned_class_that_gains_match_args_prints_additive(scratch_edit: pytest.MonkeyPatch) -> None:
    positional = tuple(
        name
        for name, parameter in inspect.signature(solar_challenge.Battery).parameters.items()
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    scratch_edit.setattr(solar_challenge.Battery, "__match_args__", positional, raising=False)

    message = _lock_failure(test_every_exported_signature_matches_frozen_surface)

    assert _printed_entry(message, "Battery") == [
        "solar_challenge.Battery",
        f"frozen:  {FROZEN_SURFACE['Battery']}",
        f"current: class[match_args] {FROZEN_SURFACE['Battery']}",
        "change:  additive",
    ]


def test_a_pinned_dataclass_whose_instances_lose_their_dict_prints_breaking(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    @dataclasses.dataclass(frozen=True, slots=True)
    class SEGTariff:
        name: str
        rate_pence_per_kwh: float

    scratch_edit.setattr(solar_challenge, "SEGTariff", SEGTariff)

    message = _lock_failure(test_every_exported_signature_matches_frozen_surface)

    assert _printed_entry(message, "SEGTariff") == [
        "solar_challenge.SEGTariff",
        f"frozen:  {FROZEN_SURFACE['SEGTariff']}",
        f"current: {FROZEN_SURFACE['SEGTariff'].replace('match_args]', 'match_args, slots]')}",
        "change:  breaking",
    ]


# ===========================================================================
# Changes since the last release: each path whose form differs from the
# released snapshot, with the task whose release note describes it
# ===========================================================================


# ---------------------------------------------------------------------------
# The paths whose forms have changed since the last release, each with the
# task that last changed it
#
# Each key is a path as the drift report prints it, less 'solar_challenge.':
# an exported name, a FROZEN_CLOSURE path, a FROZEN_MEMBERS member path, or a
# FROZEN_CALLS class path plus '.__call__'.  Each value is the id of the task
# that last changed that path, whose note
# docs/unreleased/domain-library-consumption/<id>.md exists.  The tests below
# check a path's first change since the release: a later change to a listed
# path re-points its row to its own task, which writes its own note, and only
# the FROZEN_* lock's failure message asks for that.  A release empties it.
# ---------------------------------------------------------------------------
UNRELEASED: dict[str, int] = {
    "SummaryStatistics": 1702,
    "DispatchDecision": 1702,
    "EnergyFlowResult": 1702,
    "home.SimulationResults": 1702,
    "Battery.max_discharge_kw": 1702,
    "BatteryConfig": 1704,
    "Battery.site_export_limit_kw": 1704,
    "dispatch.EventDischargeWindow": 1703,
    "GridServicesEventsConfig": 1812,
    "gridservices.EventParticipation": 1704,
    "gridservices.EventParticipation.parse": 1704,
    "GridServicesAtEvents": 1705,
    "FinanceConfig": 1706,
}


def _call_path(class_path: str) -> str:
    """The UNRELEASED spelling of the __call__ a FROZEN_CALLS row pins for *class_path*."""
    return f"{class_path}.__call__"


def _released_paths() -> set[str]:
    """Every path the released snapshot pins, by its UNRELEASED spelling."""
    return {
        *RELEASED_SURFACE,
        *RELEASED_CLOSURE,
        *_by_member_path(RELEASED_MEMBERS),
        *map(_call_path, RELEASED_CALLS),
    }


def _merged_drift(drift_by_table: Mapping[str, Mapping[str, _Drift]]) -> dict[str, _Drift]:
    """Merge each table's drift, in turn, into one map by path; a path two tables' drifts share fails, naming both tables, since one drift would hide the other."""
    merged: dict[str, _Drift] = {}
    table_of: dict[str, str] = {}
    for table, drifted in drift_by_table.items():
        shared = [path for path in drifted if path in merged]
        assert not shared, "Two tables' drifts share a path, so one would hide the other:" + "".join(
            f"\n  solar_challenge.{path} ({table_of[path]} and {table})" for path in shared
        )
        merged.update(drifted)
        table_of.update(dict.fromkeys(drifted, table))
    return merged


def _changed_since_release() -> dict[str, _Drift]:
    """Each path whose live form differs from the released snapshot's, by its UNRELEASED spelling, each lock's paths in turn."""
    return _merged_drift(
        {
            "RELEASED_SURFACE": _export_drift(RELEASED_SURFACE),
            "RELEASED_CLOSURE": _closure_drift(RELEASED_CLOSURE),
            "RELEASED_MEMBERS": _member_drift(_by_member_path(RELEASED_MEMBERS)),
            "RELEASED_CALLS": {_call_path(path): drift for path, drift in _call_drift(RELEASED_CALLS).items()},
        }
    )


def _listed_rows(rows: Mapping[str, int]) -> str:
    """Name each UNRELEASED row of *rows*, each on its own line, with its task."""
    return "".join(f"\n  solar_challenge.{path} (task {task})" for path, task in rows.items())


def test_unreleased_lists_exactly_the_paths_whose_forms_changed_since_the_release() -> None:
    """UNRELEASED lists each path whose form differs from the released snapshot, and no other.

    Fails once, naming each changed path UNRELEASED lacks with its released and current
    forms, labelled additive or breaking, then each UNRELEASED path whose form is as
    released, then each UNRELEASED path that names nothing live or released, each with
    its task.  A path the snapshot does not pin and that does not drift has no live form
    either, so the released paths tell the last two apart.
    """
    changed = _changed_since_release()
    released = _released_paths()
    unlisted = {path: drift for path, drift in changed.items() if path not in UNRELEASED}
    unchanged = {path: task for path, task in UNRELEASED.items() if path not in changed}
    stale = {path: task for path, task in unchanged.items() if path in released}
    unknown = {path: task for path, task in unchanged.items() if path not in released}
    problems = []
    if unlisted:
        entries = _drift_entries(unlisted, baseline_label="released", absent_baseline="(not in the release)")
        problems.append(
            "Surface forms differ from the released snapshot, tests/_released_surface.py, at "
            f"paths UNRELEASED does not list:{entries}\n"
            "Add an UNRELEASED row for each, mapping its path to the id of the task that "
            "changed it, and write that task's note, "
            "docs/unreleased/domain-library-consumption/<task id>.md, in the same commit. A "
            "breaking one lands only inside an open release window ('Release windows', in the "
            "'Tag / release convention' section of docs/domain-library-consumption.md)."
        )
    if stale:
        problems.append(f"UNRELEASED lists paths whose forms are as released; drop each:{_listed_rows(stale)}")
    if unknown:
        problems.append(
            "UNRELEASED lists paths that name no exported name, closure class, member or "
            "pinned __call__, live or released; respell each as a lock's drift report prints "
            f"it, a FROZEN_CALLS path ending '.__call__':{_listed_rows(unknown)}"
        )
    assert not problems, "\n".join(problems)


def test_every_task_unreleased_names_has_its_release_note(project_root: Path) -> None:
    """Each task UNRELEASED names has its note file under *project_root*; a file-existence check that reads no note."""
    missing = [
        f"{note_path(CONSUMPTION_DOC, task)} (for solar_challenge.{path})"
        for path, task in UNRELEASED.items()
        if not (project_root / note_path(CONSUMPTION_DOC, task)).is_file()
    ]
    assert not missing, (
        f"UNRELEASED names tasks whose release notes do not exist: {missing}. Each task "
        "UNRELEASED names writes its note in the commit that adds its row ('Changes merged "
        "since the last tag', in docs/domain-library-consumption.md); a release that empties "
        "UNRELEASED deletes the notes it folds."
    )


def test_the_released_snapshot_is_of_the_package_version() -> None:
    """RELEASED_VERSION is the package's version, so a version bump that keeps the old snapshot fails."""
    assert RELEASED_VERSION == solar_challenge.__version__, (
        f"The released snapshot, tests/_released_surface.py, is of {RELEASED_VERSION!r}, but "
        f"the package's version is {solar_challenge.__version__!r}. The release commit that "
        "bumps the version replaces tests/_released_surface.py's four tables with the frozen "
        "tables it releases, sets RELEASED_VERSION, and empties UNRELEASED ('Tag / release "
        "convention' in docs/domain-library-consumption.md)."
    )


def test_a_form_changed_since_the_release_that_unreleased_does_not_list_fails_naming_its_released_and_current_forms_and_its_change(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def calculate_degradation_factor(
        system_age_years: float, degradation_rate_per_year: float = 0.005, floor: float = 0.0
    ) -> float: ...

    scratch_edit.setattr(solar_challenge, "calculate_degradation_factor", calculate_degradation_factor)

    message = _lock_failure(test_unreleased_lists_exactly_the_paths_whose_forms_changed_since_the_release)

    assert _printed_entry(message, "calculate_degradation_factor") == [
        "solar_challenge.calculate_degradation_factor",
        f"released: {RELEASED_SURFACE['calculate_degradation_factor']}",
        "current:  (system_age_years: float, degradation_rate_per_year: float = 0.005, floor: float = 0.0) -> float",
        "change:   additive",
    ]


def test_an_unreleased_path_whose_form_is_as_released_fails_naming_the_entry(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    scratch_edit.setitem(UNRELEASED, "calculate_degradation_factor", 1702)

    message = _lock_failure(test_unreleased_lists_exactly_the_paths_whose_forms_changed_since_the_release)

    assert "solar_challenge.calculate_degradation_factor (task 1702)" in [
        line.strip() for line in message.splitlines()
    ]


def test_an_unreleased_path_that_names_nothing_fails_apart_from_one_whose_form_is_as_released(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    scratch_edit.setitem(UNRELEASED, "calculate_degradation_factor", 1702)
    scratch_edit.setitem(UNRELEASED, "Battery.max_discharge", 1702)

    message = _lock_failure(test_unreleased_lists_exactly_the_paths_whose_forms_changed_since_the_release)

    lines = [line.strip() for line in message.splitlines()]
    as_released = lines[lines.index("solar_challenge.calculate_degradation_factor (task 1702)") - 1]
    names_nothing = lines[lines.index("solar_challenge.Battery.max_discharge (task 1702)") - 1]
    assert as_released.endswith(":") and names_nothing.endswith(":")
    assert as_released != names_nothing


def test_a_name_new_to_all_since_the_release_prints_its_released_form_as_absent(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def scratch_name(a: int) -> int: ...

    scratch_edit.setattr(solar_challenge, "__all__", [*solar_challenge.__all__, "scratch_name"])
    scratch_edit.setattr(solar_challenge, "scratch_name", scratch_name, raising=False)

    message = _lock_failure(test_unreleased_lists_exactly_the_paths_whose_forms_changed_since_the_release)

    assert _printed_entry(message, "scratch_name") == [
        "solar_challenge.scratch_name",
        "released: (not in the release)",
        "current:  (a: int) -> int",
        "change:   additive",
    ]


def test_two_tables_whose_drifts_share_a_path_fail_naming_the_path_and_both_tables() -> None:
    drift = _Drift(baseline=None, current="(a: int) -> int", additive=True)

    message = _lock_failure(
        lambda: _merged_drift(
            {
                "RELEASED_CLOSURE": {"home.SimulationResults.Inner": drift},
                "RELEASED_MEMBERS": {"home.SimulationResults.Inner": drift},
            }
        )
    )

    assert "solar_challenge.home.SimulationResults.Inner (RELEASED_CLOSURE and RELEASED_MEMBERS)" in [
        line.strip() for line in message.splitlines()
    ]


def test_a_pinned_call_changed_since_the_release_is_listed_under_its_class_path_and_dunder_call(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    def __call__(self, config: object, start_date: object, end_date: object, *, weather: object) -> object: ...

    scratch_edit.setattr(solar_challenge.HomeSimulator, "__call__", __call__)

    message = _lock_failure(test_unreleased_lists_exactly_the_paths_whose_forms_changed_since_the_release)

    entry = _printed_entry(message, "HomeSimulator.__call__")
    assert entry[:2] == [
        "solar_challenge.HomeSimulator.__call__",
        f"released: {RELEASED_CALLS['HomeSimulator']}",
    ]
    assert entry[3:] == ["change:   breaking"]


def test_an_unreleased_task_with_no_note_file_fails_naming_the_note_to_write(
    scratch_edit: pytest.MonkeyPatch, project_root: Path
) -> None:
    scratch_edit.setitem(UNRELEASED, "calculate_degradation_factor", 999999999)

    message = _lock_failure(lambda: test_every_task_unreleased_names_has_its_release_note(project_root))

    assert note_path(CONSUMPTION_DOC, 999999999) in message
    assert "calculate_degradation_factor" in message


def test_a_changed_form_passes_once_unreleased_names_it_with_a_task_whose_note_exists(
    scratch_edit: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def calculate_degradation_factor(
        system_age_years: float, degradation_rate_per_year: float = 0.005, floor: float = 0.0
    ) -> float: ...

    scratch_edit.setattr(solar_challenge, "calculate_degradation_factor", calculate_degradation_factor)
    scratch_edit.setitem(UNRELEASED, "calculate_degradation_factor", 4242)
    for task in set(UNRELEASED.values()):
        note = tmp_path / note_path(CONSUMPTION_DOC, task)
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text("What changed.\n", encoding="utf-8")

    test_unreleased_lists_exactly_the_paths_whose_forms_changed_since_the_release()
    test_every_task_unreleased_names_has_its_release_note(tmp_path)


def test_a_version_bump_that_keeps_the_released_snapshot_fails_naming_both_versions(
    scratch_edit: pytest.MonkeyPatch,
) -> None:
    scratch_edit.setattr(solar_challenge, "__version__", "0.7.0")

    message = _lock_failure(test_the_released_snapshot_is_of_the_package_version)

    assert "'0.7.0'" in message
    assert repr(RELEASED_VERSION) in message
    assert "tests/_released_surface.py" in message


# ===========================================================================
# Name resolution: what the package resolves each name to, and what dir() lists
# ===========================================================================


# ---------------------------------------------------------------------------
# Every exported name resolves to its typed import: the object the package's
# `if TYPE_CHECKING:` block, which type checkers read, imports under that name
# ---------------------------------------------------------------------------


def _type_checking_imports() -> dict[str, tuple[str, str]]:
    """Each name the package's top-level `if TYPE_CHECKING:` block binds, mapped to
    the module it imports from and the name it imports there."""
    source = Path(solar_challenge.__file__).read_text(encoding="utf-8")
    blocks = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
    ]
    return {
        alias.asname or alias.name: (statement.module, alias.name)
        for block in blocks
        for statement in block.body
        if isinstance(statement, ast.ImportFrom) and statement.module is not None
        for alias in statement.names
    }


def test_type_checking_block_names_match_all() -> None:
    """Names bound in the TYPE_CHECKING block must equal set(__all__) plus 'Typer'.

    Reads the names the block binds through _type_checking_imports() and verifies
    they stay in sync with __all__. Adding a name to __all__ and to the lazy
    loader's map but forgetting its TYPE_CHECKING re-export would otherwise
    silently break mypy --strict for consumers without failing this package's own checks.
    """
    tc_names = set(_type_checking_imports())

    # TYPE_CHECKING block includes "Typer" for get_cli_app()'s return annotation;
    # Typer is NOT in __all__ — CLI is shipped but unfrozen.
    expected = set(solar_challenge.__all__) | {"Typer"}
    assert tc_names == expected, (
        f"TYPE_CHECKING block out of sync with __all__.\n"
        f"Extra (not in __all__ + Typer): {tc_names - expected}\n"
        f"Missing (in __all__ but not TYPE_CHECKING): {expected - tc_names}"
    )


def test_every_name_resolves_to_its_type_checking_import() -> None:
    """Each __all__ name resolves to the object the package's `if TYPE_CHECKING:`
    block imports under that name, and stays that object across accesses.

    Type checkers read that block, so the runtime and typed surfaces must agree.
    A name the block does not import is test_type_checking_block_names_match_all's
    to report.
    """
    imports = _type_checking_imports()
    misresolved: list[str] = []
    for name in solar_challenge.__all__:
        if name not in imports:
            continue
        module, source = imports[name]
        imported = getattr(import_module(module), source)
        resolved, resolved_again = getattr(solar_challenge, name), getattr(solar_challenge, name)
        if resolved is not imported or resolved_again is not imported:
            misresolved.append(f"solar_challenge.{name} is not {module}.{source}")
    assert not misresolved, (
        "Names that resolve to an object other than their TYPE_CHECKING import:\n"
        + "\n".join(misresolved)
    )


def test_tariffperiod_collision_resolved() -> None:
    """DispatchTariffPeriod and TariffPeriod are distinct objects (collision-renamed correctly).

    dispatch.TariffPeriod (Enum) is exposed as DispatchTariffPeriod.
    tariff.TariffPeriod (dataclass) is exposed as TariffPeriod.
    They must be distinct — otherwise one silently shadows the other.
    """
    assert solar_challenge.DispatchTariffPeriod is _dispatch.TariffPeriod, (
        "solar_challenge.DispatchTariffPeriod must be dispatch.TariffPeriod"
    )
    assert solar_challenge.TariffPeriod is _tariff.TariffPeriod, (
        "solar_challenge.TariffPeriod must be tariff.TariffPeriod"
    )
    assert solar_challenge.DispatchTariffPeriod is not solar_challenge.TariffPeriod, (
        "DispatchTariffPeriod and TariffPeriod must be distinct objects"
    )


# ---------------------------------------------------------------------------
# dir() lists the exported names, and an unknown name raises AttributeError
# ---------------------------------------------------------------------------


def test_unknown_attribute_raises() -> None:
    """Accessing an undefined attribute raises AttributeError."""
    with pytest.raises(AttributeError):
        _ = solar_challenge.does_not_exist


def test_dir_returns_sorted_all() -> None:
    """`dir(solar_challenge)` returns exactly sorted(__all__)."""
    assert dir(solar_challenge) == sorted(solar_challenge.__all__)


# ---------------------------------------------------------------------------
# The kind each name below is expected to resolve to: 'class', 'function' or
# 'constant', as _kind classifies it
# ---------------------------------------------------------------------------
EXPECTED_KIND: dict[str, str] = {
    "FlatRateTariff": "function",           # GOTCHA: CamelCase factory, NOT a class
    "GRID_SERVICES_RATE_BANDS": "constant", # GOTCHA: frozen-dataclass instance, NOT a class
    "DispatchTariffPeriod": "class",        # Enum alias — verifies clean class re-export
    "GridServicesBand": "class",            # StrEnum — verifies clean class re-export
    "FleetSimulate": "constant",            # GOTCHA: Callable type alias, NOT a class
    "HomesDone": "constant",                # GOTCHA: Callable type alias, NOT a class
}


def _kind(obj: object) -> str:
    """Classify obj as 'class', 'function', or 'constant' by introspection."""
    if inspect.isclass(obj):
        return "class"
    if inspect.isroutine(obj):
        return "function"
    return "constant"


def test_expected_kind_keys_match_frozen_set() -> None:
    """Sync guard: every key in EXPECTED_KIND must exist in FROZEN_SET.

    EXPECTED_KIND is a targeted gotcha-guard (not a mirror of the full surface),
    so equality is not required — only that no stale / misspelled gotcha entry
    references a name that was removed from the public surface.
    """
    stale = set(EXPECTED_KIND) - FROZEN_SET
    assert not stale, (
        f"EXPECTED_KIND contains names not in FROZEN_SET (stale/misspelled?): "
        f"{sorted(stale)}"
    )


def test_every_expected_kind_name_resolves_to_its_kind() -> None:
    """Each EXPECTED_KIND name resolves to an object of the kind EXPECTED_KIND pins for it.

    On a failure, pytest's diff of the two dicts names each name whose kind has drifted.
    """
    assert {name: _kind(getattr(solar_challenge, name)) for name in EXPECTED_KIND} == EXPECTED_KIND


# ===========================================================================
# The runtime tables agree at import: importing the package refuses __all__,
# _SYMBOL_MODULE and _SOURCE_NAME when they disagree, naming each offender
# ===========================================================================

_IMPORT_PROBE = """\
import importlib.util
import json
import sys
from pathlib import Path

package = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    "solar_challenge", package / "__init__.py", submodule_search_locations=[str(package)]
)
module = importlib.util.module_from_spec(spec)
sys.modules["solar_challenge"] = module
try:
    spec.loader.exec_module(module)
except RuntimeError as refusal:
    print(json.dumps(str(refusal)))
else:
    print(json.dumps(None))
"""


def _source_with_entry(source: str, table: str, entry: str) -> str:
    """Return *source* with *entry* written first inside the literal its module-level annotated assignment to *table* holds."""
    literals = [
        statement.value
        for statement in ast.parse(source).body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and statement.target.id == table
        and statement.value is not None
    ]
    assert len(literals) == 1, (
        f"the source holds {len(literals)} module-level annotated assignments to {table}, not one"
    )
    (literal,) = literals
    lines = source.encode("utf-8").split(b"\n")
    row, column = literal.lineno - 1, literal.col_offset + 1
    lines[row] = lines[row][:column] + entry.encode("utf-8") + lines[row][column:]
    return b"\n".join(lines).decode("utf-8")


@pytest.mark.parametrize(
    ("table", "entry", "offender"),
    [
        pytest.param("__all__", '"Battery", ', "Battery", id="a-name-listed-twice"),
        pytest.param(
            "_SOURCE_NAME", '"Ghost": "TariffPeriod", ', "Ghost", id="an-alias-of-no-exported-name"
        ),
        pytest.param("__all__", '"Ghost", ', "Ghost", id="an-exported-name-with-no-origin-module"),
        pytest.param(
            "_SYMBOL_MODULE", '"Ghost": "battery", ', "Ghost", id="an-origin-module-for-no-exported-name"
        ),
    ],
)
def test_importing_the_package_refuses_tables_that_disagree(
    tmp_path: Path, table: str, entry: str, offender: str
) -> None:
    """Importing a copy of the package whose *table* starts with *entry* raises RuntimeError naming *offender*.

    The copy runs under -O, so an assert could not stand in for the check.  The probe
    loads the copy by its path, not by a search of sys.path, so no installed
    solar_challenge can be imported in its place.  A copy of __init__.py alone suffices,
    because the package imports only importlib and typing at runtime.
    """
    package = tmp_path / "solar_challenge"
    package.mkdir()
    (package / "__init__.py").write_text(
        _source_with_entry(Path(solar_challenge.__file__).read_text(encoding="utf-8"), table, entry),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-I", "-O", "-c", _IMPORT_PROBE, str(package)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, f"the import probe failed:\n{result.stderr}"
    refusal = json.loads(result.stdout)
    assert refusal is not None and repr(offender) in refusal, (
        f"With {entry!r} written first in {table}, importing the package should raise "
        f"RuntimeError naming {offender!r}; it "
        + ("imported" if refusal is None else f"raised RuntimeError: {refusal}")
    )


# ===========================================================================
# The package imports without pvlib, and the first access of a name loads pvlib
# exactly when the submodule its typed import comes from is in
# PVLIB_IMPORTING_SUBMODULES
# ===========================================================================


_PVLIB_LOADED_PROBE = """\
import json
import sys

import solar_challenge

for public_name in sys.argv[1:]:
    getattr(solar_challenge, public_name)
print(json.dumps("pvlib" in sys.modules))
"""


def _pvlib_loaded_after_accessing(*public_names: str) -> bool:
    """Return whether pvlib is loaded once a fresh interpreter has imported solar_challenge and accessed each of *public_names*.

    The interpreter is fresh because the test process has already imported pvlib.
    """
    result = subprocess.run(
        [sys.executable, "-I", "-c", _PVLIB_LOADED_PROBE, *public_names],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    probed = "; ".join(["import solar_challenge", *(f"solar_challenge.{name}" for name in public_names)])
    assert result.returncode == 0, f"the probe of `{probed}` failed:\n{result.stderr}"
    loaded: bool = json.loads(result.stdout)
    return loaded


def test_import_is_pvlib_free() -> None:
    """`import solar_challenge` alone leaves pvlib out of sys.modules."""
    assert not _pvlib_loaded_after_accessing(), "`import solar_challenge` alone loaded pvlib"


# ---------------------------------------------------------------------------
# The submodules whose names load pvlib on first access, as the 'Lazy pvlib
# dependency' caveat in docs/domain-library-consumption.md tells consumers
# ---------------------------------------------------------------------------
PVLIB_IMPORTING_SUBMODULES: frozenset[str] = frozenset({"config", "fleet", "home", "projection", "pv", "weather"})


def _first_exported_name_per_submodule() -> dict[str, str]:
    """Each submodule an exported name's typed import comes from, mapped to the first such name in __all__ order.

    A name the `if TYPE_CHECKING:` block does not import is test_type_checking_block_names_match_all's to report.
    """
    imports = _type_checking_imports()
    first_names: dict[str, str] = {}
    for name in solar_challenge.__all__:
        if name in imports:
            module, _ = imports[name]
            first_names.setdefault(module.removeprefix(_SUBMODULE_PREFIX), name)
    return first_names


@pytest.mark.parametrize(
    ("submodule", "public_name"),
    [
        pytest.param(submodule, public_name, id=submodule)
        for submodule, public_name in sorted(_first_exported_name_per_submodule().items())
    ],
)
def test_the_first_access_of_a_public_name_loads_pvlib_exactly_for_the_listed_submodules(
    submodule: str, public_name: str
) -> None:
    """The first access of *public_name*, whose typed import comes from *submodule*, loads pvlib exactly when PVLIB_IMPORTING_SUBMODULES lists *submodule*."""
    loads_pvlib = _pvlib_loaded_after_accessing(public_name)

    assert loads_pvlib == (submodule in PVLIB_IMPORTING_SUBMODULES), (
        f"the first access of solar_challenge.{public_name} {'loads' if loads_pvlib else 'leaves unloaded'} pvlib, "
        f"and PVLIB_IMPORTING_SUBMODULES in tests/unit/test_public_api_surface.py "
        f"{'omits' if loads_pvlib else 'lists'} {submodule}. Change that set and the 'Lazy pvlib dependency' "
        "caveat in docs/domain-library-consumption.md together, so consumers learn what the name now costs"
    )


def test_every_listed_submodule_still_has_public_names() -> None:
    """Sync guard: each submodule PVLIB_IMPORTING_SUBMODULES lists is one some exported name's typed import comes from."""
    stale = PVLIB_IMPORTING_SUBMODULES - set(_first_exported_name_per_submodule())

    assert not stale, (
        f"no exported name's typed import comes from {sorted(stale)} any more, so they go from "
        "PVLIB_IMPORTING_SUBMODULES in tests/unit/test_public_api_surface.py and from the "
        "'Lazy pvlib dependency' caveat in docs/domain-library-consumption.md"
    )
