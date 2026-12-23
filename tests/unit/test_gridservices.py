# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for solar_challenge.gridservices — rate bands, events config."""

import dataclasses
import pickle
import warnings
from collections.abc import Callable

import pandas as pd
import pytest

from solar_challenge.battery import BatteryConfig
from solar_challenge.errors import ConfigurationError
from solar_challenge.event_schedule import DEFAULT_EVENT_WINDOWS, EventWindow
from solar_challenge.fleet import FleetResults
from solar_challenge.gridservices import (
    GRID_SERVICES_RATE_BANDS,
    DeliveryBaseline,
    EventParticipation,
    FlatGridServices,
    GridServicesAtEvents,
    GridServicesBand,
    GridServicesEventsConfig,
    GridServicesRateBand,
    NoGridServices,
    compute_fleet_spare_capacity_kw,
    compute_grid_services_at_events,
    resolve_grid_services_rate_band,
)
from solar_challenge.home import HomeConfig, SimulationResults
from solar_challenge.load import LoadConfig
from solar_challenge.location import Location
from solar_challenge.pv import PVConfig
from tests._unusable_numbers import NOT_FINITE_NUMBERS

_RATE_BAND_FIELDS = ("availability_gbp_per_kw_per_event", "utilisation_gbp_per_mwh", "flat_gbp_per_kw_per_year")


# ---------------------------------------------------------------------------
# GridServicesBand: the one band vocabulary (docs/prds/grid-services-pricing-model.md §9 P4)
# ---------------------------------------------------------------------------


class TestGridServicesBand:
    """GridServicesBand is the one low/central/high vocabulary, and every band entry point refuses in its words."""

    def test_members_are_the_three_bands_from_low_to_high(self) -> None:
        assert [band.value for band in GridServicesBand] == ["low", "central", "high"]

    @pytest.mark.parametrize("band", list(GridServicesBand))
    def test_a_band_formats_as_its_value(self, band: GridServicesBand) -> None:
        assert str(band) == band.value
        assert f"{band}" == band.value
        assert format(band) == band.value
        assert "{}".format(band) == band.value
        assert band == band.value
        assert hash(band) == hash(band.value)

    @pytest.mark.parametrize("band", list(GridServicesBand))
    def test_parse_returns_the_member_its_value_names(self, band: GridServicesBand) -> None:
        assert GridServicesBand.parse(band.value, what="test band") is band

    @pytest.mark.parametrize("band", list(GridServicesBand))
    def test_parse_returns_a_member_it_is_given(self, band: GridServicesBand) -> None:
        assert GridServicesBand.parse(band, what="test band") is band

    @pytest.mark.parametrize("value", ["medium", "Central", "", 5, None])
    def test_parse_refuses_any_other_value_naming_what_and_the_bands(self, value: object) -> None:
        with pytest.raises(ConfigurationError) as excinfo:
            GridServicesBand.parse(value, what="test band")

        assert str(excinfo.value) == f"test band must be one of low, central, high, got {value!r}"

    @pytest.mark.parametrize(
        ("refuse", "message"),
        [
            pytest.param(
                lambda: GridServicesEventsConfig(band="medium"),
                "GridServicesEventsConfig.band must be one of low, central, high, got 'medium'",
                id="GridServicesEventsConfig",
            ),
            pytest.param(
                lambda: GRID_SERVICES_RATE_BANDS.resolve("medium"),
                "grid-services rate band must be one of low, central, high, got 'medium'",
                id="GridServicesRateBands.resolve",
            ),
            pytest.param(
                lambda: resolve_grid_services_rate_band("medium"),
                "grid-services rate band must be one of low, central, high, got 'medium'",
                id="resolve_grid_services_rate_band",
            ),
        ],
    )
    def test_each_entry_point_refuses_an_unknown_band_with_the_one_message(
        self, refuse: Callable[[], object], message: str
    ) -> None:
        with pytest.raises(ConfigurationError) as excinfo:
            refuse()

        assert str(excinfo.value) == message


# ---------------------------------------------------------------------------
# DeliveryBaseline: the one delivery-baseline vocabulary (docs/prds/grid-services-pricing-model.md §5.10)
# ---------------------------------------------------------------------------


class TestDeliveryBaseline:
    """DeliveryBaseline names how an event's delivery is measured, and its parse refuses any other value."""

    def test_members_are_operational_then_capacity(self) -> None:
        assert [baseline.value for baseline in DeliveryBaseline] == ["operational", "capacity"]

    @pytest.mark.parametrize("baseline", list(DeliveryBaseline))
    def test_a_baseline_formats_as_its_value(self, baseline: DeliveryBaseline) -> None:
        assert str(baseline) == baseline.value
        assert f"{baseline}" == baseline.value
        assert format(baseline) == baseline.value
        assert "{}".format(baseline) == baseline.value
        assert baseline == baseline.value
        assert hash(baseline) == hash(baseline.value)

    @pytest.mark.parametrize("baseline", list(DeliveryBaseline))
    def test_parse_returns_the_member_its_value_names(self, baseline: DeliveryBaseline) -> None:
        assert DeliveryBaseline.parse(baseline.value, what="test baseline") is baseline

    @pytest.mark.parametrize("baseline", list(DeliveryBaseline))
    def test_parse_returns_a_member_it_is_given(self, baseline: DeliveryBaseline) -> None:
        assert DeliveryBaseline.parse(baseline, what="test baseline") is baseline

    @pytest.mark.parametrize("value", ["metered", "Operational", "", None, ["capacity"]])
    def test_parse_refuses_any_other_value_naming_what_and_the_baselines(self, value: object) -> None:
        with pytest.raises(ConfigurationError) as excinfo:
            DeliveryBaseline.parse(value, what="test baseline")

        assert str(excinfo.value) == f"test baseline must be one of operational, capacity, got {value!r}"


# ---------------------------------------------------------------------------
# EventParticipation: whether the fleet is enrolled in its events (docs/prds/event-dispatch-and-battery-sizing.md)
# ---------------------------------------------------------------------------


class TestEventParticipation:
    """EventParticipation names whether the fleet only observes its events or is dispatched in them, and its parse refuses any other value."""

    def test_members_are_observed_then_dispatched(self) -> None:
        assert [participation.value for participation in EventParticipation] == ["observed", "dispatched"]

    def test_parse_returns_the_member_its_value_names(self) -> None:
        assert EventParticipation.parse("observed", what="x") is EventParticipation.OBSERVED
        assert EventParticipation.parse("dispatched", what="x") is EventParticipation.DISPATCHED

    def test_parse_returns_a_member_it_is_given(self) -> None:
        assert EventParticipation.parse(EventParticipation.DISPATCHED, what="x") is EventParticipation.DISPATCHED

    @pytest.mark.parametrize("value", ["enrolled", None, 1])
    def test_parse_refuses_any_other_value_naming_what_and_the_participations(self, value: object) -> None:
        with pytest.raises(ConfigurationError) as excinfo:
            EventParticipation.parse(value, what="x")

        assert str(excinfo.value) == f"x must be one of observed, dispatched, got {value!r}"


# ---------------------------------------------------------------------------
# Step-5: GridServicesRateBand + GridServicesRateBands + module constant
# ---------------------------------------------------------------------------


class TestGridServicesRateBands:
    """Tests for GridServicesRateBand, GridServicesRateBands, and module helpers."""

    def test_module_constant_has_three_bands(self) -> None:
        """GRID_SERVICES_RATE_BANDS has resolvable low/central/high bands."""
        for band_name in ("low", "central", "high"):
            band = GRID_SERVICES_RATE_BANDS.resolve(band_name)
            assert band is not None

    def test_resolve_helper_and_constant_agree(self) -> None:
        """resolve_grid_services_rate_band('central') equals GRID_SERVICES_RATE_BANDS.resolve('central')."""
        central_via_helper = resolve_grid_services_rate_band("central")
        central_via_constant = GRID_SERVICES_RATE_BANDS.resolve("central")
        assert central_via_helper == central_via_constant
        assert isinstance(central_via_helper, GridServicesRateBand)

    def test_central_rates_are_positive(self) -> None:
        """Central band availability and utilisation rates are > 0."""
        central = GRID_SERVICES_RATE_BANDS.resolve("central")
        assert central.availability_gbp_per_kw_per_event > 0
        assert central.utilisation_gbp_per_mwh > 0

    def test_low_le_central_le_high_availability(self) -> None:
        """Low <= Central <= High for availability_gbp_per_kw_per_event."""
        low = GRID_SERVICES_RATE_BANDS.resolve("low")
        central = GRID_SERVICES_RATE_BANDS.resolve("central")
        high = GRID_SERVICES_RATE_BANDS.resolve("high")
        assert low.availability_gbp_per_kw_per_event <= central.availability_gbp_per_kw_per_event
        assert central.availability_gbp_per_kw_per_event <= high.availability_gbp_per_kw_per_event

    def test_low_le_central_le_high_utilisation(self) -> None:
        """Low <= Central <= High for utilisation_gbp_per_mwh."""
        low = GRID_SERVICES_RATE_BANDS.resolve("low")
        central = GRID_SERVICES_RATE_BANDS.resolve("central")
        high = GRID_SERVICES_RATE_BANDS.resolve("high")
        assert low.utilisation_gbp_per_mwh <= central.utilisation_gbp_per_mwh
        assert central.utilisation_gbp_per_mwh <= high.utilisation_gbp_per_mwh

    def test_unknown_band_raises_value_error(self) -> None:
        """resolve of an unknown band raises ValueError."""
        with pytest.raises(ValueError):
            resolve_grid_services_rate_band("extreme")

    @pytest.mark.parametrize("field", _RATE_BAND_FIELDS)
    def test_rate_band_refuses_a_negative_rate_naming_its_bound(self, field: str) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            dataclasses.replace(GRID_SERVICES_RATE_BANDS.central, **{field: -1.0})
        assert str(exc_info.value) == f"{field} must be at least 0, got -1.0"

    @pytest.mark.parametrize("field", _RATE_BAND_FIELDS)
    @pytest.mark.parametrize("value", NOT_FINITE_NUMBERS)
    def test_rate_band_refuses_a_rate_that_is_not_a_finite_number_naming_it(
        self, field: str, value: object
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            dataclasses.replace(GRID_SERVICES_RATE_BANDS.central, **{field: value})
        assert str(exc_info.value) == f"{field} must be a finite number, got {value!r}"

    def test_rate_band_holds_whole_rates_as_the_floats_it_reads(self) -> None:
        band = GridServicesRateBand(1, 60)
        assert (band.availability_gbp_per_kw_per_event, band.utilisation_gbp_per_mwh) == (1.0, 60.0)
        assert type(band.availability_gbp_per_kw_per_event) is float
        assert type(band.utilisation_gbp_per_mwh) is float

    def test_rate_band_is_frozen(self) -> None:
        """GridServicesRateBand is frozen — attribute assignment raises FrozenInstanceError."""
        band = GridServicesRateBand(availability_gbp_per_kw_per_event=1.0, utilisation_gbp_per_mwh=5.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            band.availability_gbp_per_kw_per_event = 2.0  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("band", "rates"),
        [
            ("low", (0.50, 30.0, 1.5)),
            ("central", (1.00, 60.0, 12.0)),
            ("high", (5.50, 330.0, 48.0)),
        ],
    )
    def test_each_band_holds_its_per_event_rates_and_its_flat_rate(
        self, band: str, rates: tuple[float, float, float]
    ) -> None:
        """Per band: (£/kW/event, £/MWh, £/kW-of-discharge-power/yr)."""
        resolved = GRID_SERVICES_RATE_BANDS.resolve(band)

        assert (
            resolved.availability_gbp_per_kw_per_event,
            resolved.utilisation_gbp_per_mwh,
            resolved.flat_gbp_per_kw_per_year,
        ) == rates

    @pytest.mark.parametrize(
        ("band", "source", "other_source"),
        [
            ("low", "DFS Utilisation Report", "LV Scheduled Utilisation"),
            ("central", "DFS Utilisation Report", "LV Scheduled Utilisation"),
            ("high", "LV Scheduled Utilisation", "DFS Utilisation Report"),
        ],
    )
    def test_each_band_names_its_own_rate_source(self, band: str, source: str, other_source: str) -> None:
        """Low and central bracket NESO's DFS; high is NGED's LV Scheduled Utilisation; all keep the flat rate's source."""
        provenance = GRID_SERVICES_RATE_BANDS.resolve(band).provenance

        assert source in provenance
        assert other_source not in provenance
        assert "flexibility-value-buildability-model" in provenance

    def test_resolve_takes_a_band_member(self) -> None:
        assert GRID_SERVICES_RATE_BANDS.resolve(GridServicesBand.HIGH) is GRID_SERVICES_RATE_BANDS.high

    def test_rate_band_built_with_only_the_per_event_rates_has_no_flat_rate(self) -> None:
        band = GridServicesRateBand(availability_gbp_per_kw_per_event=1.0, utilisation_gbp_per_mwh=5.0)

        assert band.flat_gbp_per_kw_per_year == 0.0

    def test_rate_band_accepts_a_zero_flat_rate(self) -> None:
        band = GridServicesRateBand(
            availability_gbp_per_kw_per_event=1.0,
            utilisation_gbp_per_mwh=5.0,
            flat_gbp_per_kw_per_year=0.0,
        )

        assert band.flat_gbp_per_kw_per_year == 0.0


# ---------------------------------------------------------------------------
# Step-7: GridServicesEventsConfig defaults + construction
# ---------------------------------------------------------------------------


class TestGridServicesEventsConfigDefaults:
    """GridServicesEventsConfig construction, defaults, immutability, and pickling."""

    def test_default_event_windows_structure(self) -> None:
        """DEFAULT_EVENT_WINDOWS is a non-empty tuple of EventWindow with the winter schedule."""
        assert isinstance(DEFAULT_EVENT_WINDOWS, tuple)
        assert len(DEFAULT_EVENT_WINDOWS) >= 1
        assert all(isinstance(ew, EventWindow) for ew in DEFAULT_EVENT_WINDOWS)

        ew = DEFAULT_EVENT_WINDOWS[0]
        assert set(ew.months) == {11, 12, 1, 2}
        assert set(ew.weekdays) == {0, 1, 2, 3, 4}
        assert set(ew.hours) == {16, 17, 18}
        assert ew.events_per_year == 12
        assert ew.event_hours == 3.0

    def test_default_construction(self) -> None:
        """GridServicesEventsConfig() uses all expected defaults."""
        cfg = GridServicesEventsConfig()
        assert cfg.band == "central"
        assert cfg.event_windows == DEFAULT_EVENT_WINDOWS
        assert 0.0 <= cfg.aggregator_share < 1.0
        assert 0.0 <= cfg.utilisation_factor <= 1.0
        assert cfg.availability_gbp_per_kw_per_event is None
        assert cfg.utilisation_gbp_per_mwh is None
        assert cfg.delivery_baseline == "operational"

    def test_fully_specified_config_round_trips(self) -> None:
        """All fields survive round-trip when explicitly set."""
        ews = (EventWindow(months=(12,), weekdays=(0,), hours=(17,), events_per_year=6, event_hours=2.0),)
        cfg = GridServicesEventsConfig(
            band="high",
            event_windows=ews,
            aggregator_share=0.1,
            utilisation_factor=0.8,
            availability_gbp_per_kw_per_event=2.5,
            utilisation_gbp_per_mwh=80.0,
            delivery_baseline="capacity",
        )
        assert cfg.band == "high"
        assert cfg.event_windows == ews
        assert cfg.aggregator_share == 0.1
        assert cfg.utilisation_factor == 0.8
        assert cfg.availability_gbp_per_kw_per_event == 2.5
        assert cfg.utilisation_gbp_per_mwh == 80.0
        assert cfg.delivery_baseline == "capacity"

    def test_is_frozen(self) -> None:
        """GridServicesEventsConfig is frozen — assignment raises FrozenInstanceError."""
        cfg = GridServicesEventsConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.band = "low"  # type: ignore[misc]

    def test_is_picklable(self) -> None:
        """GridServicesEventsConfig survives a pickle round-trip equal to the original."""
        cfg = GridServicesEventsConfig()
        assert pickle.loads(pickle.dumps(cfg)) == cfg


class TestGridServicesEventsConfigBand:
    """GridServicesEventsConfig holds its band as the GridServicesBand member it names, given a member or its value."""

    def test_a_band_value_is_held_as_the_member_it_names(self) -> None:
        cfg = GridServicesEventsConfig(band="high")

        assert type(cfg.band) is GridServicesBand
        assert cfg.band is GridServicesBand.HIGH

    def test_the_default_band_is_the_central_member(self) -> None:
        cfg = GridServicesEventsConfig()

        assert type(cfg.band) is GridServicesBand
        assert cfg.band is GridServicesBand.CENTRAL

    def test_a_replaced_band_value_is_held_as_the_member_it_names(self) -> None:
        cfg = dataclasses.replace(GridServicesEventsConfig(band="high"), band="low")

        assert type(cfg.band) is GridServicesBand
        assert cfg.band is GridServicesBand.LOW

    def test_a_config_given_the_member_equals_one_given_its_value(self) -> None:
        assert GridServicesEventsConfig(band=GridServicesBand.HIGH) == GridServicesEventsConfig(band="high")

    def test_the_rate_table_resolves_a_band_member(self) -> None:
        assert GRID_SERVICES_RATE_BANDS.resolve(GridServicesBand.HIGH) is GRID_SERVICES_RATE_BANDS.high
        assert resolve_grid_services_rate_band(GridServicesBand.LOW) is GRID_SERVICES_RATE_BANDS.low


# ---------------------------------------------------------------------------
# Step-9: GridServicesEventsConfig validation
# ---------------------------------------------------------------------------


class TestGridServicesEventsConfigValidation:
    """GridServicesEventsConfig.__post_init__ rejects invalid fields."""

    @pytest.mark.parametrize(
        ("field", "value", "bound"),
        [
            pytest.param("aggregator_share", -0.01, "at least 0 and less than 1", id="share-negative"),
            pytest.param("aggregator_share", 1.0, "at least 0 and less than 1", id="share-one"),
            pytest.param("aggregator_share", 1.1, "at least 0 and less than 1", id="share-above-one"),
            pytest.param("utilisation_factor", -0.01, "between 0 and 1", id="factor-negative"),
            pytest.param("utilisation_factor", 1.01, "between 0 and 1", id="factor-above-one"),
            pytest.param(
                "availability_gbp_per_kw_per_event", -0.01, "at least 0", id="availability-negative"
            ),
            pytest.param("utilisation_gbp_per_mwh", -1.0, "at least 0", id="utilisation-negative"),
        ],
    )
    def test_a_number_outside_its_range_is_refused_naming_the_range(
        self, field: str, value: float, bound: str
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            GridServicesEventsConfig(**{field: value})
        assert str(exc_info.value) == f"{field} must be {bound}, got {value!r}"

    @pytest.mark.parametrize(
        "field",
        [
            "aggregator_share",
            "utilisation_factor",
            "availability_gbp_per_kw_per_event",
            "utilisation_gbp_per_mwh",
        ],
    )
    @pytest.mark.parametrize("value", NOT_FINITE_NUMBERS)
    def test_a_number_that_is_not_a_finite_number_is_refused_naming_it(
        self, field: str, value: object
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            GridServicesEventsConfig(**{field: value})
        assert str(exc_info.value) == f"{field} must be a finite number, got {value!r}"

    def test_a_whole_aggregator_share_is_held_as_the_float_it_reads(self) -> None:
        share = GridServicesEventsConfig(aggregator_share=0).aggregator_share
        assert share == 0.0
        assert type(share) is float

    def test_empty_event_windows_raises(self) -> None:
        """Empty event_windows tuple raises ConfigurationError."""
        with pytest.raises(ConfigurationError):
            GridServicesEventsConfig(event_windows=())

    def test_unknown_band_raises(self) -> None:
        """Unknown band name raises ConfigurationError."""
        with pytest.raises(ConfigurationError):
            GridServicesEventsConfig(band="mid")

    def test_an_unknown_delivery_baseline_is_refused_naming_both_values(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            GridServicesEventsConfig(delivery_baseline="metered")

        assert isinstance(exc_info.value, ConfigurationError)
        assert str(exc_info.value) == (
            "GridServicesEventsConfig.delivery_baseline must be one of operational, capacity, got 'metered'"
        )

    def test_aggregator_share_zero_ok(self) -> None:
        """aggregator_share == 0.0 is valid."""
        cfg = GridServicesEventsConfig(aggregator_share=0.0)
        assert cfg.aggregator_share == 0.0

    def test_utilisation_factor_zero_ok(self) -> None:
        """utilisation_factor == 0.0 is valid."""
        cfg = GridServicesEventsConfig(utilisation_factor=0.0)
        assert cfg.utilisation_factor == 0.0

    def test_utilisation_factor_one_ok(self) -> None:
        """utilisation_factor == 1.0 is valid."""
        cfg = GridServicesEventsConfig(utilisation_factor=1.0)
        assert cfg.utilisation_factor == 1.0

    def test_override_rates_zero_ok(self) -> None:
        """Override rates set to 0.0 (non-negative) are accepted."""
        cfg = GridServicesEventsConfig(
            availability_gbp_per_kw_per_event=0.0,
            utilisation_gbp_per_mwh=0.0,
        )
        assert cfg.availability_gbp_per_kw_per_event == 0.0
        assert cfg.utilisation_gbp_per_mwh == 0.0


class TestGridServicesEventsConfigEnrolment:
    """GridServicesEventsConfig holds the fleet's participation in its events, the seed of their days and the site export limit."""

    def test_by_default_the_fleet_observes_with_seed_0_and_no_site_export_limit(self) -> None:
        cfg = GridServicesEventsConfig()

        assert cfg.participation is EventParticipation.OBSERVED
        assert cfg.event_day_seed == 0
        assert cfg.site_export_limit_kw is None

    def test_a_participation_value_is_held_as_the_member_it_names(self) -> None:
        cfg = GridServicesEventsConfig(participation="dispatched")  # type: ignore[arg-type]

        assert type(cfg.participation) is EventParticipation
        assert cfg.participation is EventParticipation.DISPATCHED

    def test_the_seed_is_held_as_the_whole_number_it_reads(self) -> None:
        seed = GridServicesEventsConfig(event_day_seed=7).event_day_seed

        assert seed == 7
        assert type(seed) is int

    @pytest.mark.parametrize("limit", [3, 0.0])
    def test_the_site_export_limit_is_held_as_the_float_it_reads(self, limit: float) -> None:
        held = GridServicesEventsConfig(site_export_limit_kw=limit).site_export_limit_kw

        assert held == float(limit)
        assert type(held) is float

    def test_an_unknown_participation_is_refused_naming_both_values(self) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            GridServicesEventsConfig(participation="enrolled")  # type: ignore[arg-type]

        assert str(exc_info.value) == (
            "GridServicesEventsConfig.participation must be one of observed, dispatched, got 'enrolled'"
        )

    @pytest.mark.parametrize(
        ("value", "requirement"),
        [
            pytest.param(-1, "at least 0", id="negative"),
            pytest.param(1.5, "a whole number", id="fraction"),
            pytest.param(True, "a finite number", id="boolean"),
            pytest.param("x", "a finite number", id="word"),
        ],
    )
    def test_a_seed_that_is_not_a_whole_number_of_at_least_0_is_refused_naming_it(
        self, value: object, requirement: str
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            GridServicesEventsConfig(event_day_seed=value)  # type: ignore[arg-type]

        assert str(exc_info.value) == f"event_day_seed must be {requirement}, got {value!r}"

    @pytest.mark.parametrize(
        ("value", "requirement"),
        [
            pytest.param(-0.1, "at least 0", id="negative"),
            pytest.param(float("nan"), "a finite number", id="nan"),
            pytest.param(float("inf"), "a finite number", id="infinity"),
            pytest.param(True, "a finite number", id="boolean"),
        ],
    )
    def test_a_site_export_limit_that_is_not_a_finite_number_of_at_least_0_is_refused_naming_it(
        self, value: object, requirement: str
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            GridServicesEventsConfig(site_export_limit_kw=value)  # type: ignore[arg-type]

        assert str(exc_info.value) == f"site_export_limit_kw must be {requirement}, got {value!r}"


# ---------------------------------------------------------------------------
# Helpers for TestComputeFleetSpareCapacityKw (steps 1, 3)
# ---------------------------------------------------------------------------


def _make_gs_sim_results(
    battery_soc: list[float],
    battery_discharge: list[float],
    index: pd.DatetimeIndex,
    *,
    battery_charge: list[float] | None = None,
    tariff_rate: list[float] | None = None,
) -> SimulationResults:
    """Build a minimal SimulationResults with hand-set battery_soc and battery_discharge, and optionally battery_charge and tariff_rate.

    Every other series, and battery_charge and tariff_rate when not given, is zero.
    """
    zeros = pd.Series(0.0, index=index)

    def given_or_zeros(values: list[float] | None) -> pd.Series:
        return zeros.copy() if values is None else pd.Series(values, index=index, dtype=float)

    return SimulationResults(
        generation=zeros.copy(),
        demand=zeros.copy(),
        self_consumption=zeros.copy(),
        battery_charge=given_or_zeros(battery_charge),
        battery_discharge=pd.Series(battery_discharge, index=index, dtype=float),
        battery_soc=pd.Series(battery_soc, index=index, dtype=float),
        grid_import=zeros.copy(),
        grid_export=zeros.copy(),
        import_cost=zeros.copy(),
        export_revenue=zeros.copy(),
        tariff_rate=given_or_zeros(tariff_rate),
    )


def _make_gs_fleet_results(
    homes_data: list[tuple],
) -> FleetResults:
    """Build a FleetResults from per-home (SimulationResults, HomeConfig) pairs."""
    per_home = [sim for sim, _ in homes_data]
    configs = [cfg for _, cfg in homes_data]
    return FleetResults(per_home_results=per_home, home_configs=configs)


def _make_gs_home_config(
    battery_config: BatteryConfig | None,
) -> HomeConfig:
    """Build a minimal HomeConfig with the given BatteryConfig (None for a PV-only home)."""
    return HomeConfig(
        pv_config=PVConfig(capacity_kw=4.0, azimuth=180.0, tilt=35.0),
        load_config=LoadConfig(annual_consumption_kwh=3500.0),
        battery_config=battery_config,
        location=Location.bristol(),
    )


# ---------------------------------------------------------------------------
# Step-1: compute_fleet_spare_capacity_kw — RED
# ---------------------------------------------------------------------------


class TestComputeFleetSpareCapacityKw:
    """Tests for compute_fleet_spare_capacity_kw — firm spare battery capacity at events."""

    def test_firm_multihome_avail_kw(self) -> None:
        """Two-home fleet: floor-pinned home contributes zero, other contributes min(P,E/h).

        Hand-computed expected value (non-tautological):

        Config: capacity_kwh=10, min_soc_fraction=0.1, soh=1.0, max_discharge_kw=3.0
            => min_soc_kwh = 10.0 * 1.0 * 0.1 = 1.0

        Home A in-window: soc=[4.0, 3.5, 3.0], discharge=[1.0, 1.5, 0.5]
            P_spare = 3.0 - max(1.0, 1.5, 0.5) = 3.0 - 1.5 = 1.5
            E_spare = min(4.0-1.0, 3.5-1.0, 3.0-1.0) = min(3.0, 2.5, 2.0) = 2.0
            avail_A = min(1.5, 2.0/3.0) = min(1.5, 0.6667) = 2/3

        Home B (floor-pinned): soc=[1.0, 1.0, 1.0], discharge=[0.0, 0.0, 0.0]
            E_spare = min(0.0, 0.0, 0.0) = 0.0 => avail_B = max(0, min(..., 0)) = 0

        Total = 2/3
        """
        # Dec 2 2024 = Monday (weekday=0), December (month=12) — confirmed in existing tests
        idx = pd.DatetimeIndex(
            [
                "2024-12-02 16:00",  # in-window
                "2024-12-02 17:00",  # in-window
                "2024-12-02 18:00",  # in-window
                "2024-12-02 19:00",  # out-of-window (hour 19 excluded)
            ],
            tz="Europe/London",
        )

        w = EventWindow(
            months=(12,),
            weekdays=(0,),
            hours=(16, 17, 18),
            events_per_year=12,
            event_hours=3.0,
        )

        # BatteryConfig: soh=1.0 so min_soc_kwh = capacity * min_soc_fraction exactly
        bat_cfg = BatteryConfig(
            capacity_kwh=10.0,
            max_discharge_kw=3.0,
            min_soc_fraction=0.1,
            soh=1.0,
        )
        home_cfg = _make_gs_home_config(bat_cfg)

        # Home A: partial discharge, well above floor
        sim_a = _make_gs_sim_results(
            battery_soc=[4.0, 3.5, 3.0, 3.0],
            battery_discharge=[1.0, 1.5, 0.5, 0.5],
            index=idx,
        )
        # Home B: floor-pinned (soc = min_soc_kwh throughout)
        sim_b = _make_gs_sim_results(
            battery_soc=[1.0, 1.0, 1.0, 1.0],
            battery_discharge=[0.0, 0.0, 0.0, 0.0],
            index=idx,
        )

        fleet = _make_gs_fleet_results([(sim_a, home_cfg), (sim_b, home_cfg)])

        result = compute_fleet_spare_capacity_kw(fleet, (w,))

        assert len(result) == 1, "one window → one result"
        assert result[0] >= 0.0, "I1: capacity must be non-negative"
        assert result == pytest.approx((2.0 / 3.0,))

    # -----------------------------------------------------------------------
    # Step-3: zero-condition and guard tests — RED
    # -----------------------------------------------------------------------

    def test_at_max_discharge_contributes_zero(self) -> None:
        """Home at max_discharge_kw in-window contributes 0 (I2 firmness guard).

        Hand-computed:
            Config: max_discharge_kw=3.0, capacity_kwh=10, min_soc_fraction=0.1, soh=1.0
            in-window discharge=[2.0, 3.0, 1.0]  ← touches max
            P_spare = 3.0 - max(2.0, 3.0, 1.0) = 3.0 - 3.0 = 0.0
            avail = max(0, min(0.0, ...)) = 0

        This exercises the I2 clamping — the clamped min(P_spare, ...) expression
        already handles this; no special-case code is needed.
        """
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        w = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )
        bat_cfg = BatteryConfig(capacity_kwh=10.0, max_discharge_kw=3.0, min_soc_fraction=0.1, soh=1.0)
        home_cfg = _make_gs_home_config(bat_cfg)

        # Discharge touches max_discharge_kw (=3.0) during window ⇒ P_spare = 0
        sim = _make_gs_sim_results(
            battery_soc=[5.0, 4.0, 3.0],
            battery_discharge=[2.0, 3.0, 1.0],
            index=idx,
        )
        fleet = _make_gs_fleet_results([(sim, home_cfg)])

        result = compute_fleet_spare_capacity_kw(fleet, (w,))

        assert len(result) == 1
        assert result[0] == pytest.approx(0.0), "at-max-discharge home must contribute 0"

    def test_home_without_battery_contributes_zero(self) -> None:
        """Fleet with a PV-only home (battery_config=None) must not crash.

        The PV-only home must be skipped (contributes 0) and the battery home's
        avail is returned unchanged.

        Hand-computed for battery home:
            Config: max_discharge_kw=3.0, capacity_kwh=10, min_soc_fraction=0.1, soh=1.0
            soc=[4.0, 3.5, 3.0], discharge=[1.0, 1.5, 0.5]
            P_spare = 1.5, E_spare = 2.0, avail = 2/3
        """
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        w = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )

        # Battery home
        bat_cfg = BatteryConfig(capacity_kwh=10.0, max_discharge_kw=3.0, min_soc_fraction=0.1, soh=1.0)
        bat_home = _make_gs_home_config(bat_cfg)
        sim_bat = _make_gs_sim_results(
            battery_soc=[4.0, 3.5, 3.0],
            battery_discharge=[1.0, 1.5, 0.5],
            index=idx,
        )

        # PV-only home (battery_config=None)
        pv_only_home = HomeConfig(
            pv_config=PVConfig(capacity_kw=4.0, azimuth=180.0, tilt=35.0),
            load_config=LoadConfig(annual_consumption_kwh=3500.0),
            battery_config=None,  # PV-only
            location=Location.bristol(),
        )
        sim_pv = _make_gs_sim_results(
            battery_soc=[0.0, 0.0, 0.0],
            battery_discharge=[0.0, 0.0, 0.0],
            index=idx,
        )

        fleet = _make_gs_fleet_results([(sim_bat, bat_home), (sim_pv, pv_only_home)])

        result = compute_fleet_spare_capacity_kw(fleet, (w,))

        assert len(result) == 1
        assert result[0] >= 0.0, "I1: non-negative"
        # Result must equal battery home's avail alone (2/3), PV-only home contributes 0
        assert result == pytest.approx((2.0 / 3.0,))

    def test_window_absent_from_index_is_zero(self) -> None:
        """Window absent from the home's index contributes 0; order is preserved.

        Two windows: w1 selectable by the index (hours 16-18), w2 with hours (2, 3)
        that never appear in the index.

        Hand-computed for w1 (one battery home):
            Config: max_discharge_kw=3.0, capacity_kwh=10, min_soc_fraction=0.1, soh=1.0
            soc=[4.0, 3.5, 3.0], discharge=[1.0, 1.5, 0.5]
            avail_w1 = 2/3

        For w2 (empty mask): no timesteps → contributes 0.
        """
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        w1 = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )
        # w2 matches hours 2-3, which never appear in the 3-point index above
        w2 = EventWindow(
            months=(12,), weekdays=(0,), hours=(2, 3),
            events_per_year=12, event_hours=2.0,
        )

        bat_cfg = BatteryConfig(capacity_kwh=10.0, max_discharge_kw=3.0, min_soc_fraction=0.1, soh=1.0)
        home_cfg = _make_gs_home_config(bat_cfg)
        sim = _make_gs_sim_results(
            battery_soc=[4.0, 3.5, 3.0],
            battery_discharge=[1.0, 1.5, 0.5],
            index=idx,
        )
        fleet = _make_gs_fleet_results([(sim, home_cfg)])

        result = compute_fleet_spare_capacity_kw(fleet, (w1, w2))

        assert len(result) == 2, "two windows → two results"
        assert all(v >= 0.0 for v in result), "I1: all non-negative"
        assert result[0] == pytest.approx(2.0 / 3.0), "w1 avail matches hand-computed"
        assert result[1] == pytest.approx(0.0), "absent window contributes 0"

    # -----------------------------------------------------------------------
    # Amendment pass: additional coverage — SOH derating + below-floor clamp
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        ("battery_config", "battery_soc", "spare_kw"),
        [
            pytest.param(
                BatteryConfig(capacity_kwh=10.0, max_discharge_kw=3.0, min_soc_fraction=0.1, soh=0.8),
                [3.0, 2.5, 2.0],
                0.4,
                id="soh-0.8",
            ),
            pytest.param(
                BatteryConfig(
                    capacity_kwh=10.0, max_discharge_kw=3.0, soh=0.7, min_soc_fraction=0.2, max_soc_fraction=0.8,
                ),
                [4.4, 3.4, 2.9],
                0.5,
                id="row-11",
            ),
        ],
    )
    def test_degraded_battery_uses_effective_capacity(
        self, battery_config: BatteryConfig, battery_soc: list[float], spare_kw: float
    ) -> None:
        """The floor is min_soc_fraction of the SOH-derated capacity, not of the nameplate.

        Each home discharges 0.5 kW through the 3-hour window, leaving P_spare = 3.0 - 0.5 = 2.5 kW,
        so the energy above the floor at the lowest in-window SOC decides: avail = (that SOC - floor) / 3.0.

        soh-0.8: floor = 10.0 * 0.8 * 0.1 = 0.8 kWh, so avail = (2.0 - 0.8) / 3.0 = 0.4 kW;
            a nameplate floor of 1.0 kWh would give 1/3 kW.
        row-11, PRD dispatch-configuration-below-config §9 row 11: floor = 10.0 * 0.7 * 0.2 = 1.4 kWh,
            so avail = (2.9 - 1.4) / 3.0 = 0.5 kW; a nameplate floor of 2.0 kWh would give 0.3 kW.
        """
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        w = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )
        sim = _make_gs_sim_results(
            battery_soc=battery_soc,
            battery_discharge=[0.5, 0.5, 0.5],
            index=idx,
        )
        fleet = _make_gs_fleet_results([(sim, _make_gs_home_config(battery_config))])

        assert compute_fleet_spare_capacity_kw(fleet, (w,)) == pytest.approx((spare_kw,))

    def test_soc_below_floor_clamps_to_zero(self) -> None:
        """Home whose soc dips below min_soc_kwh mid-window must contribute 0.

        This is the only path where the outer max(0.0, ...) clamp matters for
        the energy term (E_spare goes negative).  The at-max-discharge test
        exercises P_spare=0; this test exercises E_spare < 0.

        Hand-computed:
            Config: capacity_kwh=10, min_soc_fraction=0.1, soh=1.0
                ⇒ min_soc_kwh = 10.0 * 1.0 * 0.1 = 1.0
            in-window soc=[2.0, 0.8, 2.0]  ← 0.8 < 1.0 = min_soc_kwh
                discharge=[0.5, 0.5, 0.5]
            P_spare = 3.0 - 0.5 = 2.5
            E_spare = min(2.0-1.0, 0.8-1.0, 2.0-1.0) = min(1.0, -0.2, 1.0) = -0.2
            avail   = max(0.0, min(2.5, -0.2/3.0)) = max(0.0, negative) = 0.0
        """
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        w = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )
        bat_cfg = BatteryConfig(
            capacity_kwh=10.0, max_discharge_kw=3.0, min_soc_fraction=0.1, soh=1.0,
        )
        home_cfg = _make_gs_home_config(bat_cfg)
        # Middle soc value dips below the floor (1.0) ⇒ E_spare = -0.2 < 0
        sim = _make_gs_sim_results(
            battery_soc=[2.0, 0.8, 2.0],
            battery_discharge=[0.5, 0.5, 0.5],
            index=idx,
        )
        fleet = _make_gs_fleet_results([(sim, home_cfg)])

        result = compute_fleet_spare_capacity_kw(fleet, (w,))

        assert len(result) == 1
        assert result[0] >= 0.0, "I1: non-negative"
        assert result == pytest.approx((0.0,)), (
            "below-floor soc ⇒ E_spare<0 ⇒ avail must be clamped to 0"
        )


# ---------------------------------------------------------------------------
# Step-1 (γ): TestGridServicesAtEvents — frozen dataclass structure
# ---------------------------------------------------------------------------

_PER_WINDOW_FIELD_NAMES = [
    "per_window_avail_kw",
    "per_window_income_gbp",
    "per_window_avail_p50_kw",
    "per_window_avail_p90_kw",
    "per_window_displaced_self_use_kwh_per_event",
    "per_window_displaced_import_gbp_per_year",
    "per_window_battery_export_kwh_per_event",
]
_FIGURE_FIELD_NAMES = ["annual_income_gbp", *_PER_WINDOW_FIELD_NAMES]
_REFUSED_FIGURES = [
    *(pytest.param(name, float("nan"), id=f"{name}-nan") for name in _FIGURE_FIELD_NAMES),
    *(
        pytest.param(name, -0.5, id=f"{name}-negative")
        for name in _FIGURE_FIELD_NAMES
        if name != "per_window_displaced_import_gbp_per_year"
    ),
]


def _two_window_breakdown() -> GridServicesAtEvents:
    """A breakdown of two event windows that holds every invariant GridServicesAtEvents enforces."""
    return GridServicesAtEvents(
        annual_income_gbp=150.0,
        per_window_avail_kw=(1.0, 2.0),
        per_window_income_gbp=(60.0, 90.0),
        per_window_avail_p50_kw=(1.5, 2.5),
        per_window_avail_p90_kw=(0.5, 1.0),
        per_window_displaced_self_use_kwh_per_event=(2.0, 3.0),
        per_window_displaced_import_gbp_per_year=(5.0, 7.5),
        per_window_battery_export_kwh_per_event=(0.4, 0.6),
    )


class TestGridServicesAtEvents:
    """GridServicesAtEvents frozen dataclass: construction, immutability, pickling."""

    def test_import(self) -> None:
        """GridServicesAtEvents imports from solar_challenge.gridservices."""
        assert GridServicesAtEvents.__module__ == "solar_challenge.gridservices"

    def test_fields_round_trip(self) -> None:
        """All eight fields survive construction and read back equal to inputs."""
        obj = _two_window_breakdown()
        assert obj.annual_income_gbp == 150.0
        assert obj.per_window_avail_kw == (1.0, 2.0)
        assert obj.per_window_income_gbp == (60.0, 90.0)
        assert obj.per_window_avail_p50_kw == (1.5, 2.5)
        assert obj.per_window_avail_p90_kw == (0.5, 1.0)
        assert obj.per_window_displaced_self_use_kwh_per_event == (2.0, 3.0)
        assert obj.per_window_displaced_import_gbp_per_year == (5.0, 7.5)
        assert obj.per_window_battery_export_kwh_per_event == (0.4, 0.6)

    def test_a_breakdown_built_from_its_three_original_fields_is_refused(self) -> None:
        """The reliability and displaced-self-use figures are required: a breakdown cannot be built without them."""
        with pytest.raises(TypeError, match="per_window_displaced_import_gbp_per_year"):
            GridServicesAtEvents(  # type: ignore[call-arg]
                annual_income_gbp=14.958,
                per_window_avail_kw=(1.5,),
                per_window_income_gbp=(14.958,),
            )

    def test_a_breakdown_that_never_computed_its_displaced_value_is_refused(self) -> None:
        """A breakdown whose displaced-import tuple holds no entry for its window is refused, so no table sums () into £0 a year."""
        with pytest.raises(ValueError) as refusal:
            GridServicesAtEvents(
                annual_income_gbp=14.958,
                per_window_avail_kw=(1.5,),
                per_window_income_gbp=(14.958,),
                per_window_avail_p50_kw=(2.0,),
                per_window_avail_p90_kw=(1.0,),
                per_window_displaced_self_use_kwh_per_event=(2.3,),
                per_window_displaced_import_gbp_per_year=(),
                per_window_battery_export_kwh_per_event=(0.4,),
            )
        assert "per_window_displaced_import_gbp_per_year" in str(refusal.value)
        assert "()" in str(refusal.value)

    def test_a_breakdown_that_reports_no_displaced_self_use_holds_both_displaced_fields_empty(self) -> None:
        """Both displaced-self-use fields empty is the breakdown's one 'not reported': it constructs and holds ()."""
        breakdown = dataclasses.replace(
            _two_window_breakdown(),
            per_window_displaced_self_use_kwh_per_event=(),
            per_window_displaced_import_gbp_per_year=(),
        )

        assert breakdown.per_window_displaced_self_use_kwh_per_event == ()
        assert breakdown.per_window_displaced_import_gbp_per_year == ()

    @pytest.mark.parametrize("name", _PER_WINDOW_FIELD_NAMES)
    @pytest.mark.parametrize(
        "reshape",
        [
            pytest.param(lambda entries: (), id="empty"),
            pytest.param(lambda entries: (*entries, 0.0), id="one-longer"),
        ],
    )
    def test_a_per_window_field_without_one_entry_per_window_is_refused(
        self, name: str, reshape: Callable[[tuple[float, ...]], tuple[float, ...]]
    ) -> None:
        """A per-window field holding other than one entry per event window is refused, naming it and its value."""
        valid = _two_window_breakdown()
        bad = reshape(getattr(valid, name))
        with pytest.raises(ValueError) as refusal:
            dataclasses.replace(valid, **{name: bad})
        assert name in str(refusal.value)
        assert repr(bad) in str(refusal.value)

    def test_a_breakdown_of_no_event_window_is_refused(self) -> None:
        """A breakdown prices at least one event window, as GridServicesEventsConfig requires."""
        with pytest.raises(ValueError, match="at least one event window"):
            GridServicesAtEvents(
                annual_income_gbp=0.0,
                per_window_avail_kw=(),
                per_window_income_gbp=(),
                per_window_avail_p50_kw=(),
                per_window_avail_p90_kw=(),
                per_window_displaced_self_use_kwh_per_event=(),
                per_window_displaced_import_gbp_per_year=(),
                per_window_battery_export_kwh_per_event=(),
            )

    @pytest.mark.parametrize(("name", "bad"), _REFUSED_FIGURES)
    def test_a_nan_figure_or_a_capacity_energy_or_income_below_zero_is_refused(self, name: str, bad: float) -> None:
        """A NaN figure, or a capacity, energy or income below 0, is refused as such, before the income sum is checked."""
        valid = _two_window_breakdown()
        if name == "annual_income_gbp":
            replacement: object = bad
            offender = f"{name}={bad!r}"
        else:
            replacement = (bad, *getattr(valid, name)[1:])
            offender = f"{name}[0]={bad!r}"
        with pytest.raises(ValueError) as refusal:
            dataclasses.replace(valid, **{name: replacement})
        assert offender in str(refusal.value)

    def test_a_displaced_import_value_below_zero_is_kept(self) -> None:
        """A displaced import's value takes its import price's sign, so a negative price makes it below 0."""
        breakdown = dataclasses.replace(_two_window_breakdown(), per_window_displaced_import_gbp_per_year=(-0.5, 7.5))

        assert breakdown.per_window_displaced_import_gbp_per_year == (-0.5, 7.5)

    def test_an_annual_income_that_is_not_the_sum_of_the_per_window_incomes_is_refused(self) -> None:
        """annual_income_gbp is sum(per_window_income_gbp): a breakdown whose total differs is refused, naming both."""
        with pytest.raises(ValueError) as refusal:
            dataclasses.replace(_two_window_breakdown(), annual_income_gbp=151.0)
        assert "annual_income_gbp" in str(refusal.value)
        assert "151.0" in str(refusal.value)
        assert "150.0" in str(refusal.value)

    def test_single_window_fields(self) -> None:
        """Single-window construction works and fields have correct types."""
        obj = GridServicesAtEvents(
            annual_income_gbp=9.972,
            per_window_avail_kw=(1.0,),
            per_window_income_gbp=(9.972,),
            per_window_avail_p50_kw=(1.2,),
            per_window_avail_p90_kw=(0.8,),
            per_window_displaced_self_use_kwh_per_event=(1.5,),
            per_window_displaced_import_gbp_per_year=(3.0,),
            per_window_battery_export_kwh_per_event=(0.0,),
        )
        assert isinstance(obj.annual_income_gbp, float)
        assert isinstance(obj.per_window_avail_kw, tuple)
        assert isinstance(obj.per_window_income_gbp, tuple)
        assert len(obj.per_window_avail_kw) == 1
        assert len(obj.per_window_income_gbp) == 1

    def test_is_frozen(self) -> None:
        """GridServicesAtEvents is frozen — attribute assignment raises FrozenInstanceError."""
        obj = GridServicesAtEvents(
            annual_income_gbp=10.0,
            per_window_avail_kw=(1.0,),
            per_window_income_gbp=(10.0,),
            per_window_avail_p50_kw=(1.2,),
            per_window_avail_p90_kw=(0.8,),
            per_window_displaced_self_use_kwh_per_event=(1.5,),
            per_window_displaced_import_gbp_per_year=(3.0,),
            per_window_battery_export_kwh_per_event=(0.0,),
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            obj.annual_income_gbp = 20.0  # type: ignore[misc]

    def test_is_picklable(self) -> None:
        """GridServicesAtEvents survives a pickle round-trip equal to the original."""
        obj = _two_window_breakdown()
        assert pickle.loads(pickle.dumps(obj)) == obj


# ---------------------------------------------------------------------------
# Step-3 (γ): TestComputeGridServicesAtEvents — core banded pricing
# ---------------------------------------------------------------------------


class TestComputeGridServicesAtEvents:
    """Tests for compute_grid_services_at_events — banded availability + utilisation pricing.

    Fixture: single home, cap=10/soh=1.0 → floor=1.0, max_discharge_kw=4.0;
    in-window soc=[5,5,5], discharge=[3,3,3] → P_spare=1.0, E_spare=4.0, avail=1.0.
    """

    def _make_fixture(self):
        """Build a single-home fleet with hand-derived avail_kW=1.0."""
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        bat_cfg = BatteryConfig(
            capacity_kwh=10.0, max_discharge_kw=4.0, min_soc_fraction=0.1, soh=1.0,
        )
        home_cfg = _make_gs_home_config(bat_cfg)
        # in-window soc=[5,5,5], discharge=[3,3,3]:
        #   P_spare = 4.0 - 3.0 = 1.0
        #   E_spare = min(5-1, 5-1, 5-1) = 4.0
        #   avail   = min(1.0, 4.0/3.0) = 1.0
        sim = _make_gs_sim_results(
            battery_soc=[5.0, 5.0, 5.0],
            battery_discharge=[3.0, 3.0, 3.0],
            index=idx,
        )
        fleet = _make_gs_fleet_results([(sim, home_cfg)])
        w = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )
        return fleet, w

    def test_single_window_central_income(self) -> None:
        """Single window, band='central', defaults agg=0.25/util_factor=0.6 → expected income.

        Hand-derived (non-tautological):
            avail = 1.0, band=central (avail_rate=1.0, util_rate=60.0)
            avail_income = 1.0 * 1.0 * 12 = 12.0
            util_income  = 1.0 * 0.6 * 3.0 * (60/1000) * 12 = 1.296
            gross        = 13.296
            net          = 13.296 * 0.75 = 9.972
        """
        fleet, w = self._make_fixture()
        cfg = GridServicesEventsConfig(band="central", event_windows=(w,))

        # Re-derive expected income independently from the band constant
        band = GRID_SERVICES_RATE_BANDS.resolve("central")
        avail_income = 1.0 * band.availability_gbp_per_kw_per_event * w.events_per_year
        util_income = (
            1.0
            * cfg.utilisation_factor
            * w.event_hours
            * (band.utilisation_gbp_per_mwh / 1000.0)
            * w.events_per_year
        )
        expected_net = (avail_income + util_income) * (1.0 - cfg.aggregator_share)

        result = compute_grid_services_at_events(fleet, cfg)

        assert result.annual_income_gbp == pytest.approx(expected_net)

    def test_per_window_avail_kw_matches_beta(self) -> None:
        """per_window_avail_kw == approx((1.0,)) and matches compute_fleet_spare_capacity_kw."""
        fleet, w = self._make_fixture()
        cfg = GridServicesEventsConfig(band="central", event_windows=(w,))

        result = compute_grid_services_at_events(fleet, cfg)
        beta_avails = compute_fleet_spare_capacity_kw(fleet, cfg.event_windows)

        assert result.per_window_avail_kw == pytest.approx((1.0,))
        assert result.per_window_avail_kw == pytest.approx(beta_avails)

    def test_per_window_income_sums_to_annual(self) -> None:
        """len(per_window_income_gbp)==1 and sum(per_window_income_gbp)==annual_income_gbp."""
        fleet, w = self._make_fixture()
        cfg = GridServicesEventsConfig(band="central", event_windows=(w,))

        result = compute_grid_services_at_events(fleet, cfg)

        assert len(result.per_window_income_gbp) == 1
        assert sum(result.per_window_income_gbp) == pytest.approx(result.annual_income_gbp)

    def test_multi_window_income(self) -> None:
        """Two windows with distinct N=12/6, h=3.0/2.0 → per_window tuples of length 2.

        Hand-derived (both windows select same 3 in-window timesteps → avail=1.0 each):
            w1 (N=12, h=3.0): avail_income=12.0, util=1.296, gross=13.296, net=9.972
            w2 (N=6,  h=2.0): avail_income=6.0,  util=0.432, gross=6.432,  net=4.824
            annual = 9.972 + 4.824 = 14.796
        """
        fleet, w1 = self._make_fixture()
        w2 = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=6, event_hours=2.0,
        )
        cfg = GridServicesEventsConfig(band="central", event_windows=(w1, w2))

        band = GRID_SERVICES_RATE_BANDS.resolve("central")

        def _expected_net(w):
            avail_income = 1.0 * band.availability_gbp_per_kw_per_event * w.events_per_year
            util_income = (
                1.0
                * cfg.utilisation_factor
                * w.event_hours
                * (band.utilisation_gbp_per_mwh / 1000.0)
                * w.events_per_year
            )
            return (avail_income + util_income) * (1.0 - cfg.aggregator_share)

        exp_w1 = _expected_net(w1)
        exp_w2 = _expected_net(w2)

        result = compute_grid_services_at_events(fleet, cfg)

        assert len(result.per_window_avail_kw) == 2
        assert len(result.per_window_income_gbp) == 2
        assert result.per_window_income_gbp[0] == pytest.approx(exp_w1)
        assert result.per_window_income_gbp[1] == pytest.approx(exp_w2)
        assert result.annual_income_gbp == pytest.approx(exp_w1 + exp_w2)

    def test_zero_spare_fleet_income_is_zero(self) -> None:
        """Floor-pinned home: all income is 0.0 and all per-window entries are 0.0."""
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        w = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )
        # soc pinned at floor (min_soc_kwh=1.0) → E_spare=0 → avail=0
        bat_cfg = BatteryConfig(
            capacity_kwh=10.0, max_discharge_kw=4.0, min_soc_fraction=0.1, soh=1.0,
        )
        home_cfg = _make_gs_home_config(bat_cfg)
        sim = _make_gs_sim_results(
            battery_soc=[1.0, 1.0, 1.0],
            battery_discharge=[0.0, 0.0, 0.0],
            index=idx,
        )
        fleet = _make_gs_fleet_results([(sim, home_cfg)])
        cfg = GridServicesEventsConfig(band="central", event_windows=(w,))

        result = compute_grid_services_at_events(fleet, cfg)

        assert result.annual_income_gbp == 0.0
        assert all(v == 0.0 for v in result.per_window_income_gbp)
        assert all(v == 0.0 for v in result.per_window_avail_kw)

    def test_aggregator_multiplier(self) -> None:
        """agg=0.0 → full gross income; agg=0.5 → exactly half of agg=0.0 annual."""
        fleet, w = self._make_fixture()

        cfg_full = GridServicesEventsConfig(
            band="central", event_windows=(w,), aggregator_share=0.0, utilisation_factor=0.6,
        )
        cfg_half = GridServicesEventsConfig(
            band="central", event_windows=(w,), aggregator_share=0.5, utilisation_factor=0.6,
        )

        result_full = compute_grid_services_at_events(fleet, cfg_full)
        result_half = compute_grid_services_at_events(fleet, cfg_half)

        assert result_half.annual_income_gbp == pytest.approx(result_full.annual_income_gbp * 0.5)

    # -----------------------------------------------------------------------
    # Step-5: rate-override precedence — RED
    # -----------------------------------------------------------------------

    def test_both_rate_overrides_take_precedence(self) -> None:
        """Both availability and utilisation overrides supersede the band rates.

        Fixture: avail=1.0, agg=0.0, util_factor=1.0, single window (N=12, h=3.0).
        Overrides: availability_gbp_per_kw_per_event=2.0, utilisation_gbp_per_mwh=100.0.

        Hand-derived (non-tautological from override literals):
            avail_income = 1.0 * 2.0 * 12 = 24.0
            util_income  = 1.0 * 1.0 * 3.0 * (100/1000) * 12 = 3.6
            net          = (24.0 + 3.6) * 1.0 = 27.6
        Central-band-only would give: 1.0*1.0*12 + 1.0*1.0*3.0*(60/1000)*12 = 14.16 (different).
        """
        fleet, w = self._make_fixture()
        cfg = GridServicesEventsConfig(
            band="central",
            event_windows=(w,),
            aggregator_share=0.0,
            utilisation_factor=1.0,
            availability_gbp_per_kw_per_event=2.0,
            utilisation_gbp_per_mwh=100.0,
        )

        # Hand-derived from override literals (non-tautological)
        avail_income = 1.0 * 2.0 * w.events_per_year
        util_income = 1.0 * cfg.utilisation_factor * w.event_hours * (100.0 / 1000.0) * w.events_per_year
        expected_net = avail_income + util_income  # agg=0.0

        # Central-band-only (different from expected_net → confirms override is tested)
        band = GRID_SERVICES_RATE_BANDS.resolve("central")
        band_only_net = (
            1.0 * band.availability_gbp_per_kw_per_event * w.events_per_year
            + 1.0 * cfg.utilisation_factor * w.event_hours * (band.utilisation_gbp_per_mwh / 1000.0) * w.events_per_year
        )

        result = compute_grid_services_at_events(fleet, cfg)

        assert result.annual_income_gbp == pytest.approx(expected_net)
        assert result.annual_income_gbp != pytest.approx(band_only_net)

    def test_availability_only_override(self) -> None:
        """Availability override applies; utilisation falls back to band rate.

        Overrides: availability_gbp_per_kw_per_event=2.0, utilisation_gbp_per_mwh=None.

        Hand-derived:
            avail_income = 1.0 * 2.0 * 12 = 24.0        (override)
            util_income  = 1.0 * 1.0 * 3.0 * (60/1000) * 12 = 2.16  (central band)
            net          = 26.16
        """
        fleet, w = self._make_fixture()
        cfg = GridServicesEventsConfig(
            band="central",
            event_windows=(w,),
            aggregator_share=0.0,
            utilisation_factor=1.0,
            availability_gbp_per_kw_per_event=2.0,
            # utilisation_gbp_per_mwh=None (default) → use band
        )

        band = GRID_SERVICES_RATE_BANDS.resolve("central")
        avail_income = 1.0 * 2.0 * w.events_per_year  # override rate
        util_income = 1.0 * cfg.utilisation_factor * w.event_hours * (band.utilisation_gbp_per_mwh / 1000.0) * w.events_per_year
        expected_net = avail_income + util_income

        result = compute_grid_services_at_events(fleet, cfg)

        assert result.annual_income_gbp == pytest.approx(expected_net)

    def test_utilisation_only_override(self) -> None:
        """Utilisation override applies; availability falls back to band rate.

        Overrides: availability_gbp_per_kw_per_event=None, utilisation_gbp_per_mwh=100.0.

        Hand-derived:
            avail_income = 1.0 * 1.0 * 12 = 12.0        (central band)
            util_income  = 1.0 * 1.0 * 3.0 * (100/1000) * 12 = 3.6  (override)
            net          = 15.6
        """
        fleet, w = self._make_fixture()
        cfg = GridServicesEventsConfig(
            band="central",
            event_windows=(w,),
            aggregator_share=0.0,
            utilisation_factor=1.0,
            # availability_gbp_per_kw_per_event=None (default) → use band
            utilisation_gbp_per_mwh=100.0,
        )

        band = GRID_SERVICES_RATE_BANDS.resolve("central")
        avail_income = 1.0 * band.availability_gbp_per_kw_per_event * w.events_per_year
        util_income = 1.0 * cfg.utilisation_factor * w.event_hours * (100.0 / 1000.0) * w.events_per_year
        expected_net = avail_income + util_income

        result = compute_grid_services_at_events(fleet, cfg)

        assert result.annual_income_gbp == pytest.approx(expected_net)

    # -----------------------------------------------------------------------
    # Amendment pass: band-resolution coverage for all three bands
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize("band_name", ["low", "central", "high"])
    def test_all_bands_band_resolution(self, band_name: str) -> None:
        """Band-resolution branch validated for all three bands (no overrides).

        Uses the standard fixture (avail=1.0) and re-derives expected income from
        GRID_SERVICES_RATE_BANDS.resolve(band_name) in-test — non-tautological
        because the rate constants are independent of the function under test.

        This catches a mis-routing regression (e.g. always using 'central' rates)
        for 'low' and 'high' bands, which the existing single-band tests cannot.
        """
        fleet, w = self._make_fixture()
        cfg = GridServicesEventsConfig(band=band_name, event_windows=(w,))

        band = GRID_SERVICES_RATE_BANDS.resolve(band_name)
        avail_income = 1.0 * band.availability_gbp_per_kw_per_event * w.events_per_year
        util_income = (
            1.0
            * cfg.utilisation_factor
            * w.event_hours
            * (band.utilisation_gbp_per_mwh / 1000.0)
            * w.events_per_year
        )
        expected_net = (avail_income + util_income) * (1.0 - cfg.aggregator_share)

        result = compute_grid_services_at_events(fleet, cfg)

        assert result.annual_income_gbp == pytest.approx(expected_net)
        assert result.per_window_avail_kw == pytest.approx((1.0,))

    # -----------------------------------------------------------------------
    # Amendment pass: multi-home fleet income end-to-end
    # -----------------------------------------------------------------------

    def test_multi_home_fleet_income_reflects_summed_avail(self) -> None:
        """Two battery homes → income reflects sum of per-home avail_kW (end-to-end).

        Home A: max_discharge_kw=4.0, soc=[5,5,5], discharge=[3,3,3]
            P_spare = 4.0 - 3.0 = 1.0
            E_spare = min(5-1, 5-1, 5-1) = 4.0
            avail_A = min(1.0, 4.0/3.0) = 1.0

        Home B: max_discharge_kw=5.0, soc=[5,5,5], discharge=[2,2,2]
            P_spare = 5.0 - 2.0 = 3.0
            E_spare = min(5-1, 5-1, 5-1) = 4.0
            avail_B = min(3.0, 4.0/3.0) = 4/3

        Fleet total avail = 1.0 + 4/3 = 7/3.

        Expected income is re-derived from avail=7/3 and
        GRID_SERVICES_RATE_BANDS.resolve('central') — not by calling the SUT —
        so this is a non-tautological assertion that income scales with summed avail.
        """
        idx = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
            tz="Europe/London",
        )
        w = EventWindow(
            months=(12,), weekdays=(0,), hours=(16, 17, 18),
            events_per_year=12, event_hours=3.0,
        )

        # Home A: avail_A = 1.0 (same as _make_fixture single-home)
        bat_a = BatteryConfig(
            capacity_kwh=10.0, max_discharge_kw=4.0, min_soc_fraction=0.1, soh=1.0,
        )
        home_a = _make_gs_home_config(bat_a)
        sim_a = _make_gs_sim_results(
            battery_soc=[5.0, 5.0, 5.0],
            battery_discharge=[3.0, 3.0, 3.0],
            index=idx,
        )

        # Home B: max_discharge_kw=5.0, discharge=[2,2,2] → avail_B = 4/3
        bat_b = BatteryConfig(
            capacity_kwh=10.0, max_discharge_kw=5.0, min_soc_fraction=0.1, soh=1.0,
        )
        home_b = _make_gs_home_config(bat_b)
        sim_b = _make_gs_sim_results(
            battery_soc=[5.0, 5.0, 5.0],
            battery_discharge=[2.0, 2.0, 2.0],
            index=idx,
        )

        fleet = _make_gs_fleet_results([(sim_a, home_a), (sim_b, home_b)])
        cfg = GridServicesEventsConfig(band="central", event_windows=(w,))

        # Independent reference: avail from β, income re-derived from band constant
        expected_avail = 1.0 + 4.0 / 3.0  # 7/3
        band = GRID_SERVICES_RATE_BANDS.resolve("central")
        avail_income = expected_avail * band.availability_gbp_per_kw_per_event * w.events_per_year
        util_income = (
            expected_avail
            * cfg.utilisation_factor
            * w.event_hours
            * (band.utilisation_gbp_per_mwh / 1000.0)
            * w.events_per_year
        )
        expected_net = (avail_income + util_income) * (1.0 - cfg.aggregator_share)

        result = compute_grid_services_at_events(fleet, cfg)

        # per_window_avail_kw must match β and equal the hand-derived fleet sum
        beta_avails = compute_fleet_spare_capacity_kw(fleet, cfg.event_windows)
        assert result.per_window_avail_kw == pytest.approx(beta_avails)
        assert result.per_window_avail_kw == pytest.approx((expected_avail,))
        assert result.annual_income_gbp == pytest.approx(expected_net)


# ---------------------------------------------------------------------------
# Pricing values: each prices a simulated fleet (PRD §9 P1, P2)
# ---------------------------------------------------------------------------


def _fleet_of_two_battery_homes_and_a_pv_only_home() -> FleetResults:
    """Battery homes at 2.5 and 3.0 kW discharge, plus a PV-only home, on a December weekday evening.

    Each battery home holds 10 kWh (floor 1.0 kWh) at SOC 5.0 kWh, discharging
    1.0 kW, so it is firm in the default winter window.
    """
    idx = pd.DatetimeIndex(
        ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 18:00"],
        tz="Europe/London",
    )
    battery_homes = [
        (
            _make_gs_sim_results([5.0, 5.0, 5.0], [1.0, 1.0, 1.0], idx),
            _make_gs_home_config(
                BatteryConfig(
                    capacity_kwh=10.0,
                    max_discharge_kw=max_discharge_kw,
                    min_soc_fraction=0.1,
                    soh=1.0,
                )
            ),
        )
        for max_discharge_kw in (2.5, 3.0)
    ]
    pv_only_home = (
        _make_gs_sim_results([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], idx),
        _make_gs_home_config(None),
    )
    return _make_gs_fleet_results([*battery_homes, pv_only_home])


class TestPricingValuesPriceAFleet:
    """NoGridServices, FlatGridServices and GridServicesEventsConfig each price a simulated fleet."""

    def test_no_grid_services_prices_zero(self) -> None:
        fleet = _fleet_of_two_battery_homes_and_a_pv_only_home()

        assert NoGridServices().annual_income_gbp(fleet) == 0.0

    def test_flat_prices_its_rate_per_kw_of_battery_discharge(self) -> None:
        """12 £/kW-yr × (2.5 + 3.0) kW = £66; the PV-only home adds nothing."""
        fleet = _fleet_of_two_battery_homes_and_a_pv_only_home()

        assert FlatGridServices(12.0).annual_income_gbp(fleet) == pytest.approx(66.0)

    def test_events_config_prices_what_compute_grid_services_at_events_prices(self) -> None:
        fleet = _fleet_of_two_battery_homes_and_a_pv_only_home()
        cfg = GridServicesEventsConfig()
        priced = compute_grid_services_at_events(fleet, cfg).annual_income_gbp

        assert priced > 0.0
        assert cfg.annual_income_gbp(fleet) == priced

    @pytest.mark.parametrize("rate", [0.0, -1.0])
    def test_flat_refuses_a_rate_that_is_not_positive_naming_its_bound(self, rate: float) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            FlatGridServices(rate)
        assert str(exc_info.value) == f"income_per_kw_per_year_gbp must be greater than 0, got {rate!r}"

    @pytest.mark.parametrize("rate", NOT_FINITE_NUMBERS)
    def test_flat_refuses_a_rate_that_is_not_a_finite_number_naming_it(self, rate: object) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            FlatGridServices(rate)
        assert str(exc_info.value) == f"income_per_kw_per_year_gbp must be a finite number, got {rate!r}"

    def test_flat_holds_a_whole_rate_as_the_float_it_reads(self) -> None:
        rate = FlatGridServices(12).income_per_kw_per_year_gbp
        assert rate == 12.0
        assert type(rate) is float

    def test_pricing_values_are_frozen(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            FlatGridServices(12.0).income_per_kw_per_year_gbp = 48.0  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            NoGridServices().income_per_kw_per_year_gbp = 12.0  # type: ignore[attr-defined]


class TestWorkedCapacityAtEventsFigure:
    """The model doc's worked figure: what each band pays for 1 kW of firm spare capacity a year."""

    @pytest.mark.parametrize(
        ("band", "expected"),
        [("central", 9.972), ("low", 4.986), ("high", 54.846)],
    )
    def test_band_prices_one_kw_of_firm_spare_capacity(self, band: str, expected: float) -> None:
        """A default 5 kWh battery all year at SOC 3.5 kWh, discharging 0.5 kW.

        Spare = min(2.5 − 0.5, (3.5 − 0.5) / 3 h) = 1.0 kW in the default winter
        window. Central: (1.00 × 12 + 0.6 × 3 h × 0.060 £/kWh × 12) × (1 − 0.25)
        = £9.972; low halves central's rates. High: (5.50 × 12 + 0.6 × 3 h ×
        0.330 £/kWh × 12) × (1 − 0.25) = £54.846.
        """
        idx = pd.date_range(
            "2024-01-01 00:00", "2024-12-31 23:00", freq="h", tz="Europe/London"
        )
        sim = _make_gs_sim_results([3.5] * len(idx), [0.5] * len(idx), idx)
        fleet = _make_gs_fleet_results(
            [(sim, _make_gs_home_config(BatteryConfig.default_5kwh()))]
        )

        assert compute_fleet_spare_capacity_kw(
            fleet, DEFAULT_EVENT_WINDOWS
        ) == pytest.approx((1.0,))
        assert GridServicesEventsConfig(band=band).annual_income_gbp(
            fleet
        ) == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# An event window the simulated period never enters warns (PRD §9 P3, §5.4)
# ---------------------------------------------------------------------------

_JUNE_2024_HOURS = pd.date_range(
    "2024-06-01 00:00", "2024-06-30 23:00", freq="h", tz="Europe/London"
)

_DEFAULT_WINDOW_FIELDS = (
    "months=(11, 12, 1, 2)",
    "weekdays=(0, 1, 2, 3, 4)",
    "hours=(16, 17, 18)",
)


def _june_only_battery_fleet() -> FleetResults:
    """A default 5 kWh battery home simulated over June 2024 only, at SOC 3.5 kWh discharging 0.5 kW."""
    steps = len(_JUNE_2024_HOURS)
    sim = _make_gs_sim_results([3.5] * steps, [0.5] * steps, _JUNE_2024_HOURS)
    return _make_gs_fleet_results(
        [(sim, _make_gs_home_config(BatteryConfig.default_5kwh()))]
    )


def _user_warning_texts(record: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in record if issubclass(w.category, UserWarning)]


class TestUnobservedEventWindowWarns:
    """compute_grid_services_at_events names each event window the fleet's simulated index never enters."""

    def test_warns_once_naming_the_window_and_the_simulated_span(self) -> None:
        fleet = _june_only_battery_fleet()

        with pytest.warns(UserWarning) as record:
            result = compute_grid_services_at_events(fleet, GridServicesEventsConfig())

        texts = _user_warning_texts(record.list)
        assert len(texts) == 1, texts
        for fragment in (
            *_DEFAULT_WINDOW_FIELDS,
            str(_JUNE_2024_HOURS[0]),
            str(_JUNE_2024_HOURS[-1]),
        ):
            assert fragment in texts[0]
        assert result.annual_income_gbp == 0.0

    def test_a_fleet_without_a_battery_does_not_warn(self) -> None:
        zeros = [0.0] * len(_JUNE_2024_HOURS)
        sim = _make_gs_sim_results(zeros, zeros, _JUNE_2024_HOURS)
        pv_only_fleet = _make_gs_fleet_results([(sim, _make_gs_home_config(None))])

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = compute_grid_services_at_events(
                pv_only_fleet, GridServicesEventsConfig()
            )

        assert _user_warning_texts(record) == []
        assert result.annual_income_gbp == 0.0

    def test_only_the_unobserved_window_warns(self) -> None:
        june_window = EventWindow(
            months=(6,),
            weekdays=(0, 1, 2, 3, 4),
            hours=(16, 17, 18),
            events_per_year=12,
            event_hours=3.0,
        )
        cfg = GridServicesEventsConfig(
            event_windows=(DEFAULT_EVENT_WINDOWS[0], june_window)
        )
        fleet = _june_only_battery_fleet()

        with pytest.warns(UserWarning) as record:
            result = compute_grid_services_at_events(fleet, cfg)

        texts = _user_warning_texts(record.list)
        assert len(texts) == 1, texts
        assert _DEFAULT_WINDOW_FIELDS[0] in texts[0]
        assert "months=(6,)" not in texts[0]
        assert result.per_window_income_gbp[0] == 0.0
        assert result.per_window_avail_p50_kw[0] == 0.0
        assert result.per_window_avail_p90_kw[0] == 0.0
        assert result.per_window_displaced_self_use_kwh_per_event[0] == 0.0
        assert result.per_window_displaced_import_gbp_per_year[0] == 0.0
        assert result.annual_income_gbp == pytest.approx(result.per_window_income_gbp[1])
        assert result.annual_income_gbp > 0.0

    def test_each_pricing_attributes_the_warning_to_its_caller(self) -> None:
        fleet = _june_only_battery_fleet()
        cfg = GridServicesEventsConfig()

        with pytest.warns(UserWarning) as breakdown:
            compute_grid_services_at_events(fleet, cfg)
        with pytest.warns(UserWarning) as income:
            cfg.annual_income_gbp(fleet)

        assert [w.filename for w in breakdown.list] == [__file__]
        assert [w.filename for w in income.list] == [__file__]



# ---------------------------------------------------------------------------
# Firm capacity per event day, booked at the mean (PRD §9 P6, P7; §5.9 C9)
# ---------------------------------------------------------------------------

_TWO_DECEMBER_EVENT_DAYS = pd.date_range(
    "2024-12-02 00:00", "2024-12-03 23:59", freq="1min", tz="Europe/London"
)


def _by_time_of_day(
    index: pd.DatetimeIndex, values: dict[tuple[str, str], float], elsewhere: float = 0.0
) -> list[float]:
    """Each row of *index*'s value: that of the time-of-day span, first to last minute inclusive, holding the row; *elsewhere* outside every span."""
    series = pd.Series(elsewhere, index=index)
    for (first, last), value in values.items():
        series.iloc[index.indexer_between_time(first, last)] = value
    return series.tolist()


def _two_event_day_fleet(
    *, a_floor_minute: bool = True, evening_discharge_kw: float = 1.0, recharge_at: str = "20:30"
) -> FleetResults:
    """Homes A and B, each a default 5 kWh battery, over Monday 2 and Tuesday 3 December 2024, two days of the default winter window, at one-minute rows.

    Each home sits at 3.5 kWh, 3.0 kWh above its 0.5 kWh floor, and discharges 0.5 kW
    through the window (16:00-18:59) and *evening_discharge_kw* over the evening
    after it (19:00-20:29), then charges at 1.0 kW for the one minute *recharge_at*;
    its tariff is 0.30 £/kWh over that evening and 0.10 elsewhere. With
    *a_floor_minute*, home A sits at its 0.5 kWh floor for one minute, 17:30 on
    2 December.
    """
    index = _TWO_DECEMBER_EVENT_DAYS
    discharge = _by_time_of_day(
        index, {("16:00", "18:59"): 0.5, ("19:00", "20:29"): evening_discharge_kw}
    )
    charge = _by_time_of_day(index, {(recharge_at, recharge_at): 1.0})
    tariff = _by_time_of_day(index, {("19:00", "20:29"): 0.30}, elsewhere=0.10)
    soc_b = [3.5] * len(index)
    soc_a = list(soc_b)
    if a_floor_minute:
        soc_a[index.get_loc(pd.Timestamp("2024-12-02 17:30", tz="Europe/London"))] = 0.5
    home = _make_gs_home_config(BatteryConfig.default_5kwh())
    return _make_gs_fleet_results(
        [
            (_make_gs_sim_results(soc, discharge, index, battery_charge=charge, tariff_rate=tariff), home)
            for soc in (soc_a, soc_b)
        ]
    )


class TestFirmCapacityPerEventDay:
    """Firm spare capacity is measured per event day under the delivery baseline, booked at the mean over event days, with the 50% and 90% reliability capacities beside it.

    On _two_event_day_fleet, P = 2.5 kW, the floor is 0.5 kWh and the window lasts
    h = 3 h. Operational: avail(home, d) = max(0, min(P − max discharge, min(soc −
    floor) / h)) over d's in-window minutes, so home A gives 0 on 2 December (its
    floor minute) and 1.0 on 3 December, and home B 1.0 on both: the fleet's daily
    totals are (1.0, 2.0).
    """

    def test_a_floor_minute_zeroes_that_day_not_the_season(self) -> None:
        """The mean of (1.0, 2.0); the season minimum, A's 0 plus B's 1.0, gave 1.0."""
        fleet = _two_event_day_fleet()

        assert compute_fleet_spare_capacity_kw(fleet, DEFAULT_EVENT_WINDOWS) == pytest.approx((1.5,))
        assert compute_fleet_spare_capacity_kw(
            fleet, DEFAULT_EVENT_WINDOWS, "operational"
        ) == pytest.approx((1.5,))

    def test_the_breakdown_books_the_mean_and_reports_the_reliability_capacities(self) -> None:
        """p50 is the 1st largest of the 2 daily totals and p90 the 2nd (⌈0.9 × 2⌉), not numpy's interpolated 1.1."""
        result = compute_grid_services_at_events(_two_event_day_fleet(), GridServicesEventsConfig())

        assert result.per_window_avail_kw == pytest.approx((1.5,))
        assert result.per_window_avail_p50_kw == pytest.approx((2.0,))
        assert result.per_window_avail_p90_kw == pytest.approx((1.0,))
        assert result.annual_income_gbp == pytest.approx(1.5 * 9.972)

    def test_an_event_day_is_a_date_on_the_index_s_own_clock(self) -> None:
        """A June window at 00:00-01:59 BST, 23:00-00:59 UTC: one home at 2.5 kWh through 3 June's window and 4.5 kWh through 4 June's gives 1.0 and 2.0 kW over h = 2 h, mean 1.5.

        Grouped by UTC date the same rows would make three event days, 1.0, 1.0 and
        2.0 kW, mean 4/3.
        """
        index = pd.date_range("2024-06-03 00:00", "2024-06-04 23:00", freq="1h", tz="Europe/London")
        after_midnight = EventWindow(
            months=(6,), weekdays=(0, 1, 2, 3, 4, 5, 6), hours=(0, 1), events_per_year=12, event_hours=2.0
        )
        soc = pd.Series(3.5, index=index)
        soc.loc[(index.day == 3) & (index.hour < 2)] = 2.5
        soc.loc[(index.day == 4) & (index.hour < 2)] = 4.5
        sim = _make_gs_sim_results(soc.tolist(), [0.0] * len(index), index)
        fleet = _make_gs_fleet_results([(sim, _make_gs_home_config(BatteryConfig.default_5kwh()))])

        assert compute_fleet_spare_capacity_kw(fleet, (after_midnight,)) == pytest.approx((1.5,))

    def test_the_capacity_baseline_counts_the_whole_window_discharge(self) -> None:
        """Capacity: avail(home, d) = max(0, min(P, (soc(16:00) − floor) / h)) = min(2.5, 3.0 / 3) = 1.0 on each home-day; the own discharge is not subtracted and A's floor minute is after 16:00."""
        fleet = _two_event_day_fleet()

        assert compute_fleet_spare_capacity_kw(
            fleet, DEFAULT_EVENT_WINDOWS, "capacity"
        ) == pytest.approx((2.0,))
        result = compute_grid_services_at_events(
            fleet, GridServicesEventsConfig(delivery_baseline="capacity")
        )
        assert result.per_window_avail_kw == pytest.approx((2.0,))
        assert result.per_window_avail_p50_kw == pytest.approx((2.0,))
        assert result.per_window_avail_p90_kw == pytest.approx((2.0,))

    def test_an_unknown_baseline_is_refused_naming_both_values(self) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            compute_fleet_spare_capacity_kw(_two_event_day_fleet(), DEFAULT_EVENT_WINDOWS, "metered")

        assert str(exc_info.value) == "delivery_baseline must be one of operational, capacity, got 'metered'"

    def test_a_home_whose_index_lacks_an_event_day_adds_nothing_to_it(self) -> None:
        """Home B on both days and home C, its index 3 December alone, at 1.0 kW each: the daily totals over the union of dates are (1.0, 2.0)."""
        two_days = _two_event_day_fleet()
        third_of_december = pd.date_range(
            "2024-12-03 00:00", "2024-12-03 23:59", freq="1min", tz="Europe/London"
        )
        steps = len(third_of_december)
        home_c = _make_gs_sim_results([3.5] * steps, [0.5] * steps, third_of_december)
        fleet = _make_gs_fleet_results(
            [
                (two_days.per_home_results[1], two_days.home_configs[1]),
                (home_c, _make_gs_home_config(BatteryConfig.default_5kwh())),
            ]
        )

        result = compute_grid_services_at_events(fleet, GridServicesEventsConfig())

        assert compute_fleet_spare_capacity_kw(fleet, DEFAULT_EVENT_WINDOWS) == pytest.approx((1.5,))
        assert result.per_window_avail_kw == pytest.approx((1.5,))
        assert result.per_window_avail_p50_kw == pytest.approx((2.0,))
        assert result.per_window_avail_p90_kw == pytest.approx((1.0,))


_EVERY_DAY_AT_FIVE_PM = EventWindow(
    months=tuple(range(1, 13)), weekdays=tuple(range(7)), hours=(17,), events_per_year=12, event_hours=1.0
)


def _daily_capacity_fleet(per_home_avail_kw: list[list[float]]) -> FleetResults:
    """Default 5 kWh homes sharing one hourly index from Monday 1 January 2024, a day per value, nothing charging or discharging.

    Each home sits at 3.5 kWh except at 17:00 on day d, when it holds its 0.5 kWh
    floor plus its list's d-th value: under _EVERY_DAY_AT_FIVE_PM (h = 1 h) that
    value is its firm capacity on day d.
    """
    index = pd.date_range(
        "2024-01-01", periods=24 * len(per_home_avail_kw[0]), freq="1h", tz="Europe/London"
    )
    homes = []
    for avail_kw in per_home_avail_kw:
        soc = pd.Series(3.5, index=index)
        soc.loc[index.hour == 17] = [0.5 + kw for kw in avail_kw]
        sim = _make_gs_sim_results(soc.tolist(), [0.0] * len(index), index)
        homes.append((sim, _make_gs_home_config(BatteryConfig.default_5kwh())))
    return _make_gs_fleet_results(homes)


class TestReliabilityRank:
    """The capacity available on at least q of the n event days is the ⌈q·n⌉-th largest of the fleet's daily totals, never a rounded rank or an interpolated percentile."""

    def test_the_rank_rounds_up(self) -> None:
        """Daily totals 1.0, 0.5, 1.5, 0.75 and 1.25 kW.

        50% takes the ⌈2.5⌉ = 3rd largest, 1.0, where round(2.5) = 2 takes 1.25.
        90% takes the ⌈4.5⌉ = 5th, 0.5, where round(4.5) = 4 takes 0.75 and numpy's
        interpolated 10th percentile is 0.6.
        """
        result = compute_grid_services_at_events(
            _daily_capacity_fleet([[1.0, 0.5, 1.5, 0.75, 1.25]]),
            GridServicesEventsConfig(event_windows=(_EVERY_DAY_AT_FIVE_PM,)),
        )

        assert result.per_window_avail_kw == pytest.approx((1.0,))
        assert result.per_window_avail_p50_kw == pytest.approx((1.0,))
        assert result.per_window_avail_p90_kw == pytest.approx((0.5,))

    def test_c9_the_season_minimum_never_exceeds_the_90_percent_capacity(self) -> None:
        """Two homes whose low days differ, so the fleet's daily totals are 1.25, 1.5, 2.0, 2.0 and 2.0 kW.

        The 0.5.0 tag's season minimum takes each home's least capacity over the
        season, on a shared index its least daily figure: 0.5 + 0.25 = 0.75 kW.
        """
        per_home_avail_kw = [[1.0, 0.5, 1.5, 0.75, 1.25], [0.25, 1.0, 0.5, 1.25, 0.75]]
        season_minimum_kw = sum(min(avail_kw) for avail_kw in per_home_avail_kw)

        result = compute_grid_services_at_events(
            _daily_capacity_fleet(per_home_avail_kw),
            GridServicesEventsConfig(event_windows=(_EVERY_DAY_AT_FIVE_PM,)),
        )

        assert season_minimum_kw <= result.per_window_avail_p90_kw[0] <= result.per_window_avail_p50_kw[0]


class TestOnlyTheBreakdownReadsTheStepLength:
    """The capacity and the income need no step length; the breakdown reads one to report the displaced self-use's energy.

    One default 5 kWh home at 3.5 kWh discharging 0.5 kW, its index 16:00, 17:00,
    17:30 and 19:00 on Monday 2 December 2024: its rows are not evenly spaced, so
    SimulationResults.window refuses it.
    """

    @staticmethod
    def _unevenly_spaced_fleet() -> FleetResults:
        index = pd.DatetimeIndex(
            ["2024-12-02 16:00", "2024-12-02 17:00", "2024-12-02 17:30", "2024-12-02 19:00"],
            tz="Europe/London",
        )
        sim = _make_gs_sim_results([3.5] * len(index), [0.5] * len(index), index)
        return _make_gs_fleet_results([(sim, _make_gs_home_config(BatteryConfig.default_5kwh()))])

    def test_the_capacity_and_the_income_read_no_step_length(self) -> None:
        """min(2.5 − 0.5, (3.5 − 0.5) / 3) = 1.0 kW on its one event day, priced at £9.972 per kW."""
        fleet = self._unevenly_spaced_fleet()

        assert compute_fleet_spare_capacity_kw(fleet, DEFAULT_EVENT_WINDOWS) == pytest.approx((1.0,))
        assert GridServicesEventsConfig().annual_income_gbp(fleet) == pytest.approx(9.972)

    def test_the_breakdown_refuses_an_index_with_no_step_length(self) -> None:
        with pytest.raises(ValueError, match="evenly spaced"):
            compute_grid_services_at_events(self._unevenly_spaced_fleet(), GridServicesEventsConfig())


# ---------------------------------------------------------------------------
# The displaced evening self-use is reported beside the income, never netted (PRD §9 P8; §5.9 C10)
# ---------------------------------------------------------------------------


class TestDisplacedEveningSelfUse:
    """Each home-day displaces min(avail × h, the discharge after the window until the next recharge, the next event day's window or the index end), valued at that span's mean tariff; the income does not subtract it.

    On _two_event_day_fleet each home discharges 1.0 kW from 19:00 to 20:29 and
    recharges at 20:30: 1.5 kWh at 0.30 £/kWh, under the 3.0 kWh a 1.0 kW home-day
    holds over the 3 h window.
    """

    def test_each_home_day_displaces_its_capacity_up_to_the_evening_discharge_before_recharge(self) -> None:
        """Home A on 2 December has avail 0, so displaces 0; every other home-day 1.5 kWh: fleet daily (1.5, 3.0), mean 2.25 kWh, at 0.30 £/kWh over 12 events a year."""
        result = compute_grid_services_at_events(_two_event_day_fleet(), GridServicesEventsConfig())
        no_evening_discharge = compute_grid_services_at_events(
            _two_event_day_fleet(evening_discharge_kw=0.0), GridServicesEventsConfig()
        )

        assert result.per_window_displaced_self_use_kwh_per_event == pytest.approx((2.25,))
        assert result.per_window_displaced_import_gbp_per_year == pytest.approx((2.25 * 0.30 * 12,))
        assert result.annual_income_gbp == pytest.approx(1.5 * 9.972)
        assert result.annual_income_gbp == pytest.approx(no_evening_discharge.annual_income_gbp)

    def test_without_the_floor_minute_every_home_day_displaces_its_evening_discharge(self) -> None:
        result = compute_grid_services_at_events(
            _two_event_day_fleet(a_floor_minute=False), GridServicesEventsConfig()
        )

        assert result.per_window_displaced_self_use_kwh_per_event == pytest.approx((3.0,))
        assert result.per_window_displaced_import_gbp_per_year == pytest.approx((3.0 * 0.30 * 12,))

    def test_the_capacity_baseline_displaces_each_home_days_evening_discharge(self) -> None:
        """Under capacity every home-day's avail is 1.0 kW, so each displaces min(3.0, 1.5) kWh."""
        result = compute_grid_services_at_events(
            _two_event_day_fleet(), GridServicesEventsConfig(delivery_baseline="capacity")
        )

        assert result.per_window_displaced_self_use_kwh_per_event == pytest.approx((3.0,))

    @staticmethod
    def _one_home_never_recharging(tariff_rate: float) -> FleetResults:
        """One home, avail 1.0 kW each day, never recharging and discharging 0.05 kW outside the window at *tariff_rate* £/kWh.

        2 December's span runs from 19:00 to 15:59 on 3 December, 21 h × 0.05 = 1.05 kWh;
        3 December's runs to the index's end at 23:59, 5 h × 0.05 = 0.25 kWh. Per event,
        (1.05 + 0.25) / 2 = 0.65 kWh.
        """
        index = _TWO_DECEMBER_EVENT_DAYS
        sim = _make_gs_sim_results(
            [3.5] * len(index),
            _by_time_of_day(index, {("16:00", "18:59"): 0.5}, elsewhere=0.05),
            index,
            tariff_rate=[tariff_rate] * len(index),
        )
        return _make_gs_fleet_results([(sim, _make_gs_home_config(BatteryConfig.default_5kwh()))])

    def test_the_span_stops_at_the_next_event_day_or_the_end_of_the_index(self) -> None:
        """0.65 kWh per event at 0.10 £/kWh is worth 0.65 × 0.10 × 12 = £0.78 a year."""
        result = compute_grid_services_at_events(self._one_home_never_recharging(0.10), GridServicesEventsConfig())

        assert result.per_window_displaced_self_use_kwh_per_event == pytest.approx((0.65,))
        assert result.per_window_displaced_import_gbp_per_year == pytest.approx((0.78,))

    def test_a_negative_import_price_values_the_displaced_self_use_below_zero(self) -> None:
        """0.65 kWh per event at -0.05 £/kWh is worth 0.65 × -0.05 × 12 = -£0.39 a year; the income is the configuration's."""
        fleet = self._one_home_never_recharging(-0.05)

        result = compute_grid_services_at_events(fleet, GridServicesEventsConfig())

        assert result.per_window_displaced_import_gbp_per_year == pytest.approx((-0.39,))
        assert result.annual_income_gbp == GridServicesEventsConfig().annual_income_gbp(fleet)

    def test_a_negative_discharge_after_the_window_is_refused_only_by_the_breakdown(self) -> None:
        """A -1.0 kW evening discharge displaces a self-use below 0, which the breakdown refuses; the income still prices the fleet."""
        fleet = _two_event_day_fleet(evening_discharge_kw=-1.0)

        with pytest.raises(ValueError, match="per_window_displaced_self_use_kwh_per_event"):
            compute_grid_services_at_events(fleet, GridServicesEventsConfig())
        assert GridServicesEventsConfig().annual_income_gbp(fleet) == pytest.approx(1.5 * 9.972)

    def test_a_recharge_straight_after_the_window_displaces_nothing(self) -> None:
        """A charge at 19:00 leaves an empty span: 0 kWh worth £0, not a NaN mean tariff."""
        result = compute_grid_services_at_events(
            _two_event_day_fleet(recharge_at="19:00"), GridServicesEventsConfig()
        )

        assert result.per_window_displaced_self_use_kwh_per_event == (0.0,)
        assert result.per_window_displaced_import_gbp_per_year == (0.0,)
