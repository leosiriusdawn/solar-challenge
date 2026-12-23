# SPDX-License-Identifier: AGPL-3.0-or-later
"""scenarios/bristol-phase1-nged-lv.yaml: bristol-phase1-flex.yaml's fleet enrolled in NGED's LV Scheduled Utilisation, every Nov–Feb weekday evening, on the capacity baseline under NGED's clawback."""

import dataclasses

import pytest

from solar_challenge.config import ScenarioConfig, load_scenario
from solar_challenge.event_schedule import drawn_event_days
from solar_challenge.gridservices import EventParticipation, GridServicesEventsConfig
from tests._calendar_dates import every_date
from tests._repository_paths import SCENARIOS_DIR


@pytest.fixture(scope="module")
def nged() -> ScenarioConfig:
    return load_scenario(SCENARIOS_DIR / "bristol-phase1-nged-lv.yaml")


@pytest.fixture(scope="module")
def flex() -> ScenarioConfig:
    return load_scenario(SCENARIOS_DIR / "bristol-phase1-flex.yaml")


def _events_pricing(scenario: ScenarioConfig) -> GridServicesEventsConfig:
    assert scenario.finance is not None
    pricing = scenario.finance.grid_services_model
    assert isinstance(pricing, GridServicesEventsConfig)
    return pricing


def test_the_fleet_location_period_seg_rate_and_flex_band_are_the_flex_scenarios(
    nged: ScenarioConfig, flex: ScenarioConfig
) -> None:
    assert nged.homes == flex.homes
    assert nged.location == flex.location
    assert nged.period == flex.period
    assert nged.seg_tariff_pence_per_kwh == flex.seg_tariff_pence_per_kwh
    assert nged.flex_band == flex.flex_band


def test_only_the_grid_services_pricing_differs_from_the_flex_scenarios_finance(
    nged: ScenarioConfig, flex: ScenarioConfig
) -> None:
    assert nged.finance is not None
    assert flex.finance is not None
    assert dataclasses.replace(nged.finance, grid_services_model=flex.finance.grid_services_model) == flex.finance


def test_the_pricing_is_ngeds_utilisation_only_award_declared_at_1_kw_per_battery_home_under_its_clawback(
    nged: ScenarioConfig,
) -> None:
    pricing = _events_pricing(nged)

    assert pricing.participation is EventParticipation.DISPATCHED
    assert pricing.delivery_baseline == "capacity"
    assert (pricing.declared_kw_per_home, pricing.grace_factor, pricing.penalisation_multiplier) == (1.0, 0.05, 3.0)
    assert pricing.availability_gbp_per_kw_per_event == 0.0
    assert pricing.utilisation_gbp_per_mwh == 214.0
    assert pricing.utilisation_factor == 1.0
    assert pricing.aggregator_share == 0.25
    assert pricing.site_export_limit_kw is None


def test_its_one_window_is_every_nov_to_feb_weekday_from_17_00_to_19_00(nged: ScenarioConfig) -> None:
    (window,) = _events_pricing(nged).event_windows

    assert window.months == (11, 12, 1, 2)
    assert window.weekdays == (0, 1, 2, 3, 4)
    assert window.hours == (17, 18)
    assert window.event_hours == 2.0


def test_every_eligible_weekday_of_the_period_is_drawn_and_booked_once(nged: ScenarioConfig) -> None:
    pricing = _events_pricing(nged)
    (window,) = pricing.event_windows
    period_days = every_date(nged.period.first_day, nged.period.last_day)
    winter_weekdays = tuple(day for day in period_days if day.month in (11, 12, 1, 2) and day.weekday() < 5)

    drawn = drawn_event_days(window, period_days, pricing.event_day_seed, position=0)

    assert drawn == winter_weekdays
    assert window.events_per_year == len(winter_weekdays) == 87
