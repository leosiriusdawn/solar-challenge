# SPDX-License-Identifier: AGPL-3.0-or-later
"""Grid-services event-window model for domestic battery capacity-at-events pricing.

Encodes the event-window scheduling and banded-rate decomposition for the
capacity-at-events grid-services pricing model introduced in the enhanced
grid-services PRD (docs/prds/enhanced-grid-services-capacity-at-events.md).

Key public symbols:

* :class:`EventWindow` — frozen dataclass describing *when* grid-service events
  can occur (months, weekdays, hours), with a :meth:`~EventWindow.mask` helper
  that returns a boolean :class:`pandas.Series` selecting in-window timesteps.
* :class:`GridServicesBand` — the one low / central / high uncertainty-band
  vocabulary, whose :meth:`~GridServicesBand.parse` refuses any other value.
* :class:`DeliveryBaseline` — the one operational / capacity delivery-baseline
  vocabulary, whose :meth:`~DeliveryBaseline.parse` refuses any other value.
* :class:`EventParticipation` — the one observed / dispatched vocabulary of the
  fleet's part in its events, whose :meth:`~EventParticipation.parse` refuses
  any other value.
* :class:`GridServicesRateBand` — frozen dataclass holding per-event availability
  and utilisation rates, and a flat rate per kW of battery discharge power per
  year, for one uncertainty band.
* :class:`GridServicesRateBands` — frozen container for the three canonical
  (low / central / high) bands with a :meth:`~GridServicesRateBands.resolve`
  helper.
* :data:`GRID_SERVICES_RATE_BANDS` — module-level constant holding every
  grid-services rate per band.
* :func:`resolve_grid_services_rate_band` — convenience helper delegating to
  the module constant.
* :data:`DEFAULT_EVENT_WINDOWS` — default winter-weekday-16:00-19:00 schedule
  per PRD open-Q4.
* :class:`GridServicesEventsConfig` — frozen dataclass combining band selection,
  event windows, aggregator share, and utilisation factor; its
  :meth:`~GridServicesEventsConfig.annual_income_gbp` prices a simulated fleet.
* :func:`drawn_event_days` — the seeded draw of the days of a simulated period
  on which an event window's events fall.
* :func:`enrolled_event_windows` — the event windows a dispatched fleet's
  battery homes are enrolled in over a simulated period, and pricing expects
  them to carry.
* :data:`OPERATIONAL_BASELINE_DAYS` — how many of the most recent working days
  with no event a dispatched fleet's operational delivery is baselined on, as
  NESO's DFS baseline (P376 BL01) chooses them.
* :class:`NoGridServices` — frozen pricing value under which a fleet earns no
  grid-services income.
* :class:`FlatGridServices` — frozen pricing value paying a flat rate per kW of
  installed battery discharge power per year.
* :data:`GridServicesModel` — the union of the three pricing values, each of
  which prices a simulated fleet with ``annual_income_gbp(fleet_results)``.
* :func:`compute_fleet_spare_capacity_kw` — per event window, the mean over
  event days of the fleet's daily firm spare dispatchable battery capacity (kW),
  under a named delivery baseline.
* :class:`GridServicesAtEvents` — frozen dataclass holding the banded
  availability + utilisation income breakdown returned by
  :func:`compute_grid_services_at_events`.
* :func:`compute_grid_services_at_events` — applies the banded availability +
  utilisation pricing formula per event window, returning a
  :class:`GridServicesAtEvents` breakdown.
"""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import date, timedelta
from enum import StrEnum
from functools import cache, partial
from typing import TYPE_CHECKING, Literal, NamedTuple, Optional, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from solar_challenge.battery import BatteryConfig
from solar_challenge.dispatch import EventDischargeWindow
from solar_challenge.errors import ConfigurationError
from solar_challenge.event_schedule import DEFAULT_EVENT_WINDOWS, EventWindow, drawn_event_days
from solar_challenge.number_fields import (
    NON_NEGATIVE,
    POSITIVE,
    UNIT_INTERVAL,
    Interval,
    as_finite_float,
    as_whole_number,
    read_field,
)
from solar_challenge.timebase import SimulationWindow
from solar_challenge.uk_calendar import is_clock_change_day, is_working_day

if TYPE_CHECKING:
    from solar_challenge.fleet import FleetResults
    from solar_challenge.home import SimulationResults


# ---------------------------------------------------------------------------
# GridServicesBand + DeliveryBaseline + EventParticipation: the word-valued fields' vocabularies
# ---------------------------------------------------------------------------


_Word = TypeVar("_Word", bound=StrEnum)


def _member_named(vocabulary: type[_Word], value: object, *, what: str) -> _Word:
    """The member of *vocabulary* that *value* names: a member's value, exactly, or a member itself.

    Every word-valued field's ``parse`` reads through this one refusal.

    Raises:
        ConfigurationError: If *value* is anything else; the message names
            *what*, the members' values in order and *value*.
    """
    if isinstance(value, str):
        try:
            return vocabulary(value)
        except ValueError:
            pass
    raise ConfigurationError.must_be(
        what, f"one of {', '.join(member.value for member in vocabulary)}", got=value
    )


class GridServicesBand(StrEnum):
    """The three uncertainty bands every grid-services rate is quoted in, from low to high."""

    LOW = "low"
    CENTRAL = "central"
    HIGH = "high"

    @classmethod
    def parse(cls, value: object, *, what: str) -> "GridServicesBand":
        """Return the band *value* names, refusing any other value as :func:`_member_named` does."""
        return _member_named(cls, value, what=what)


class DeliveryBaseline(StrEnum):
    """How an event's delivery is measured: operational, the increment above the battery's own discharge, as NESO's DFS measures it; capacity, the battery's whole window discharge, as NGED baselines domestic storage."""

    OPERATIONAL = "operational"
    CAPACITY = "capacity"

    @classmethod
    def parse(cls, value: object, *, what: str) -> "DeliveryBaseline":
        """Return the baseline *value* names, refusing any other value as :func:`_member_named` does."""
        return _member_named(cls, value, what=what)


class EventParticipation(StrEnum):
    """The fleet's part in its events: observed, it runs its own dispatch and is priced from the spare capacity it leaves; dispatched, it is enrolled, each battery home discharging at full power through each drawn event window."""

    OBSERVED = "observed"
    DISPATCHED = "dispatched"

    @classmethod
    def parse(cls, value: object, *, what: str) -> "EventParticipation":
        """Return the participation *value* names, refusing any other value as :func:`_member_named` does."""
        return _member_named(cls, value, what=what)


# ---------------------------------------------------------------------------
# GridServicesRateBand + GridServicesRateBands
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridServicesRateBand:
    """One uncertainty band's grid-services rates: per event, and flat per kW of battery discharge power per year.

    Capacity-at-events pricing reads the per-event rates; flat pricing reads
    the flat rate.

    Attributes:
        availability_gbp_per_kw_per_event: Availability payment per kW of
            contracted discharge capacity per activation event (£/kW/event).
        utilisation_gbp_per_mwh: Utilisation payment per MWh of actual energy
            dispatched during events (£/MWh).
        provenance: Source reference for these rates.
        flat_gbp_per_kw_per_year: Flat payment per kW of installed battery
            discharge power per year (£/kW/yr); >= 0 and finite.
    """

    availability_gbp_per_kw_per_event: float
    utilisation_gbp_per_mwh: float
    provenance: str = ""
    flat_gbp_per_kw_per_year: float = 0.0

    def __post_init__(self) -> None:
        """Read the three rates through number_fields as finite numbers of at least 0, holding the floats read."""
        read_field(self, "availability_gbp_per_kw_per_event", as_finite_float, NON_NEGATIVE)
        read_field(self, "utilisation_gbp_per_mwh", as_finite_float, NON_NEGATIVE)
        read_field(self, "flat_gbp_per_kw_per_year", as_finite_float, NON_NEGATIVE)


@dataclass(frozen=True)
class GridServicesRateBands:
    """Container for the three canonical (low / central / high) rate bands.

    Attributes:
        low: Pessimistic rate scenario.
        central: Central-estimate rate scenario.
        high: Optimistic rate scenario.
    """

    low: GridServicesRateBand
    central: GridServicesRateBand
    high: GridServicesRateBand

    def resolve(self, band: GridServicesBand) -> GridServicesRateBand:
        """Return the band matching *band*.

        Args:
            band: A :class:`GridServicesBand`; its value string
                (``"low"``, ``"central"`` or ``"high"``) is read alike at
                runtime.

        Returns:
            The matching :class:`GridServicesRateBand`.

        Raises:
            ConfigurationError: If *band* is not a band (a ValueError).
        """
        match GridServicesBand.parse(band, what="grid-services rate band"):
            case GridServicesBand.LOW:
                return self.low
            case GridServicesBand.CENTRAL:
                return self.central
            case GridServicesBand.HIGH:
                return self.high


_NESO_DFS_BIDS = (
    "per-event rates bracket what NESO's Demand Flexibility Service accepted live bids paid "
    'in the default window (NESO data portal "DFS Utilisation Report", 2024/25 and 2025/26): '
    "1 kW accepted in every half-hour of Nov-Feb weekdays 16:00-19:00 grossed £19.8 and £7.4, "
    "about £15 and £5.5 net of a 25% aggregator share, "
    "DFS being pay-as-bid and utilisation-only (DFS Service Terms v4.0, Schedule 1)"
)
_NGED_LV_SCHEDULED_UTILISATION = (
    "per-event rates are NGED's LV Scheduled Utilisation award for domestic storage "
    "(NGED Connected Data Portal trades_results_summary.csv, Winter 2026/27, "
    "domestic storage median £214/MWh)"
)
_FLAT_RATE_SOURCE = (
    "flat rates: consulting 2026-06-16-flexibility-value-buildability-model.md §1.1 "
    "+ docs/prds/flexibility-value-finance-integration.md §6"
)
_RATE_RULING = "Leo's ruling on task 1708, 2026-11-29"


def _band_provenance(per_event_source: str) -> str:
    """Join a band's per-event source with the flat rates' source and the ruling that set the per-event rates."""
    return f"{per_event_source}; {_FLAT_RATE_SOURCE}; {_RATE_RULING}"


# The two columns are independent calibrations of the same bands (docs/cost-recovery-finance-model.md §8.1).
GRID_SERVICES_RATE_BANDS: GridServicesRateBands = GridServicesRateBands(
    low=GridServicesRateBand(
        availability_gbp_per_kw_per_event=0.50,
        utilisation_gbp_per_mwh=30.0,
        provenance=_band_provenance(_NESO_DFS_BIDS),
        flat_gbp_per_kw_per_year=1.5,
    ),
    central=GridServicesRateBand(
        availability_gbp_per_kw_per_event=1.00,
        utilisation_gbp_per_mwh=60.0,
        provenance=_band_provenance(_NESO_DFS_BIDS),
        flat_gbp_per_kw_per_year=12.0,
    ),
    high=GridServicesRateBand(
        availability_gbp_per_kw_per_event=5.50,
        utilisation_gbp_per_mwh=330.0,
        provenance=_band_provenance(_NGED_LV_SCHEDULED_UTILISATION),
        flat_gbp_per_kw_per_year=48.0,
    ),
)


def resolve_grid_services_rate_band(band: GridServicesBand) -> GridServicesRateBand:
    """Validate *band* and return the corresponding :class:`GridServicesRateBand`.

    Delegates to :meth:`GRID_SERVICES_RATE_BANDS.resolve`.

    Args:
        band: A :class:`GridServicesBand`; its value string (``"low"``,
            ``"central"`` or ``"high"``) is read alike at runtime.

    Returns:
        The matching :class:`GridServicesRateBand` from
        :data:`GRID_SERVICES_RATE_BANDS`.

    Raises:
        ConfigurationError: If *band* is not a band (a ValueError).
    """
    return GRID_SERVICES_RATE_BANDS.resolve(band)


# ---------------------------------------------------------------------------
# GridServicesEventsConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridServicesEventsConfig:
    """Configuration for the capacity-at-events grid-services pricing model.

    Attributes:
        band: Uncertainty band, held as the :class:`GridServicesBand` it
            names; its value string (``"low"``, ``"central"`` or ``"high"``)
            is read as that member.
        event_windows: Tuple of :class:`EventWindow` objects describing when
            activation events can occur.
        aggregator_share: Fraction of gross income paid to the aggregator;
            must be in ``[0, 1)``.
        utilisation_factor: Expected fraction of contracted capacity actually
            dispatched during events; must be in ``[0, 1]``.
        availability_gbp_per_kw_per_event: Optional override for the
            availability rate (£/kW/event).  If ``None``, the rate is taken
            from :data:`GRID_SERVICES_RATE_BANDS` via *band*.
        utilisation_gbp_per_mwh: Optional override for the utilisation rate
            (£/MWh).  If ``None``, the rate is taken from
            :data:`GRID_SERVICES_RATE_BANDS` via *band*.
        delivery_baseline: How an event's delivery is measured, a
            :class:`DeliveryBaseline` value (``"operational"`` or
            ``"capacity"``).
        participation: The fleet's part in its events, held as the
            :class:`EventParticipation` it names; its value string
            (``"observed"`` or ``"dispatched"``) is read as that member.
        event_day_seed: The seed :func:`drawn_event_days` draws each window's
            event days with, a whole number of at least 0; read only when the
            fleet is dispatched.
        site_export_limit_kw: The most a home may export in a step in which
            its battery exports, PV excess included, a finite number of at
            least 0, or ``None`` for no limit; read only when the fleet is
            dispatched.  It does not curtail PV export in a step in which the
            battery exports nothing.
        declared_kw_per_home: The kW each battery home declares for its events, a
            finite number above 0, against which each step's discharge is capped
            and clawed back (docs/cost-recovery-finance-model.md §8.1); or ``None``
            for no declaration, its delivery paid uncapped.
        grace_factor: The fraction of the declaration a step may fall short of and
            still be paid in full, in ``[0, 1]``; set exactly when
            *declared_kw_per_home* is.
        penalisation_multiplier: How many times its shortfall below the grace a
            step's pay loses, a finite number of at least 0; set exactly when
            *declared_kw_per_home* is.  A declaration is read only when the fleet
            is dispatched on the capacity delivery baseline.
    """

    band: GridServicesBand = GridServicesBand.CENTRAL
    event_windows: tuple[EventWindow, ...] = DEFAULT_EVENT_WINDOWS
    aggregator_share: float = 0.25
    utilisation_factor: float = 0.6
    availability_gbp_per_kw_per_event: Optional[float] = None
    utilisation_gbp_per_mwh: Optional[float] = None
    delivery_baseline: str = "operational"
    participation: EventParticipation = EventParticipation.OBSERVED
    event_day_seed: int = 0
    site_export_limit_kw: Optional[float] = None
    declared_kw_per_home: Optional[float] = None
    grace_factor: Optional[float] = None
    penalisation_multiplier: Optional[float] = None

    def __post_init__(self) -> None:
        """Read the numbers through number_fields in declaration order, holding what they read, and hold the band and the participation as the members they name, then refuse an unknown band, delivery baseline or participation, no event windows, or a declaration that is partial or not dispatched on the capacity baseline, raising ConfigurationError."""
        read_field(self, "aggregator_share", as_finite_float, Interval(0, 1, high_open=True))
        read_field(self, "utilisation_factor", as_finite_float, UNIT_INTERVAL)
        read_field(self, "availability_gbp_per_kw_per_event", as_finite_float, NON_NEGATIVE, optional=True)
        read_field(self, "utilisation_gbp_per_mwh", as_finite_float, NON_NEGATIVE, optional=True)
        read_field(self, "event_day_seed", as_whole_number, NON_NEGATIVE)
        read_field(self, "site_export_limit_kw", as_finite_float, NON_NEGATIVE, optional=True)
        read_field(self, "declared_kw_per_home", as_finite_float, POSITIVE, optional=True)
        read_field(self, "grace_factor", as_finite_float, UNIT_INTERVAL, optional=True)
        read_field(self, "penalisation_multiplier", as_finite_float, NON_NEGATIVE, optional=True)
        object.__setattr__(self, "band", GridServicesBand.parse(self.band, what="GridServicesEventsConfig.band"))
        baseline = DeliveryBaseline.parse(self.delivery_baseline, what="GridServicesEventsConfig.delivery_baseline")
        object.__setattr__(
            self,
            "participation",
            EventParticipation.parse(self.participation, what="GridServicesEventsConfig.participation"),
        )
        if not self.event_windows:
            raise ConfigurationError(
                "GridServicesEventsConfig.event_windows must be a non-empty tuple"
            )
        declaration = (self.declared_kw_per_home, self.grace_factor, self.penalisation_multiplier)
        if any(value is None for value in declaration) and any(value is not None for value in declaration):
            raise ConfigurationError(
                "GridServicesEventsConfig's declared_kw_per_home, grace_factor and penalisation_multiplier are set"
                " together, the capacity NGED's clawback is assessed against, or all None for none; got"
                f" declared_kw_per_home={self.declared_kw_per_home!r}, grace_factor={self.grace_factor!r},"
                f" penalisation_multiplier={self.penalisation_multiplier!r}"
            )
        if self.declared_kw_per_home is not None and self.participation is not EventParticipation.DISPATCHED:
            raise ConfigurationError(
                "GridServicesEventsConfig.declared_kw_per_home is read only when the fleet is dispatched on the"
                f" capacity delivery baseline; got participation={self.participation.value}"
            )
        if self.declared_kw_per_home is not None and baseline is not DeliveryBaseline.CAPACITY:
            raise ConfigurationError(
                "GridServicesEventsConfig.declared_kw_per_home is read only when the fleet is dispatched on the"
                f" capacity delivery baseline; got delivery_baseline={baseline.value}"
            )

    def annual_income_gbp(self, fleet_results: "FleetResults") -> float:
        """Return the annual capacity-at-events income this configuration prices *fleet_results* at.

        In £ per year, net of the aggregator share:
        ``compute_grid_services_at_events(fleet_results, self).annual_income_gbp``,
        priced on the same path without the displaced self-use and battery export
        that breakdown also reports, so an observed fleet's pricing reads no step
        length of the fleet's indices and refuses no displaced self-use below 0; a
        dispatched fleet's metered delivery reads each battery home's step length.

        Raises:
            ConfigurationError: If a battery home carries other event windows than
                this configuration's participation gives it, as
                :func:`compute_grid_services_at_events` refuses it.
        """
        return float(sum(_net_income_per_window_gbp(self, _priced_windows(fleet_results, self).totals)))


# ---------------------------------------------------------------------------
# The event days a dispatched fleet is enrolled on
# ---------------------------------------------------------------------------


def _drawn_days_by_window(events: GridServicesEventsConfig, period: SimulationWindow) -> tuple[tuple[date, ...], ...]:
    """The days each of *events*' windows draws over *period*'s dates, in window order, none for a window no day of the period is eligible for: :func:`drawn_event_days` with the events' seed at the window's position."""
    dates = tuple(period.first_day + timedelta(days=offset) for offset in range(period.days))
    return tuple(
        drawn_event_days(window, dates, events.event_day_seed, position=position)
        for position, window in enumerate(events.event_windows)
    )


def enrolled_event_windows(events: GridServicesEventsConfig, period: SimulationWindow) -> tuple[EventDischargeWindow, ...]:
    """The event windows a dispatched fleet's battery homes are enrolled in over *period*, and pricing expects them to carry.

    One :class:`~solar_challenge.dispatch.EventDischargeWindow` per window of *events* that
    draws a day of *period*, in window order: the days :func:`drawn_event_days` draws over
    the period's dates with the events' seed at the window's position, in the window's
    hours.  A window that draws no day is omitted.  Only the period's dates are read.
    """
    return _enrolled_windows(events, _drawn_days_by_window(events, period))


def _enrolled_windows(
    events: GridServicesEventsConfig, drawn_by_window: tuple[tuple[date, ...], ...]
) -> tuple[EventDischargeWindow, ...]:
    """One EventDischargeWindow per window of *events* whose entry of *drawn_by_window* holds a day, in window order: those days, in the window's hours."""
    return tuple(
        EventDischargeWindow(days=days, hours=window.hours)
        for window, days in zip(events.event_windows, drawn_by_window, strict=True)
        if days
    )


# ---------------------------------------------------------------------------
# The fleet's battery homes
# ---------------------------------------------------------------------------


def _battery_homes(
    fleet_results: "FleetResults",
) -> list[tuple["SimulationResults", BatteryConfig]]:
    """Each home of *fleet_results* with a battery: its simulated results and its battery configuration, in fleet order.

    A PV-only home (``battery_config is None``) has no battery to price.  A
    length mismatch between ``per_home_results`` and ``home_configs`` raises
    ValueError rather than truncating the fleet to the shorter list.
    """
    return [
        (sim, home.battery_config)
        for sim, home in zip(
            fleet_results.per_home_results, fleet_results.home_configs, strict=True
        )
        if home.battery_config is not None
    ]


# ---------------------------------------------------------------------------
# NoGridServices + FlatGridServices + GridServicesModel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoGridServices:
    """The pricing under which a fleet earns no grid-services income."""

    def annual_income_gbp(self, fleet_results: "FleetResults") -> float:
        """Return 0.0: no fleet earns grid-services income under this pricing."""
        return 0.0


@dataclass(frozen=True)
class FlatGridServices:
    """A flat grid-services rate per kW of installed battery discharge power per year.

    Attributes:
        income_per_kw_per_year_gbp: Income per kW of battery discharge power per
            year, net of the aggregator share (£/kW/yr); > 0 and finite.  Zero
            income is :class:`NoGridServices`.
    """

    income_per_kw_per_year_gbp: float

    def __post_init__(self) -> None:
        """Read the rate through number_fields as a finite number greater than 0, holding the float read."""
        read_field(self, "income_per_kw_per_year_gbp", as_finite_float, POSITIVE)

    def annual_income_gbp(self, fleet_results: "FleetResults") -> float:
        """Return the rate × the installed discharge power of the fleet's batteries, in £ per year.

        The power is the sum of ``battery_config.max_discharge_kw`` over the
        homes of *fleet_results* that have a battery.
        """
        return self.income_per_kw_per_year_gbp * sum(
            battery_config.max_discharge_kw
            for _, battery_config in _battery_homes(fleet_results)
        )


GridServicesModel: TypeAlias = NoGridServices | FlatGridServices | GridServicesEventsConfig


# ---------------------------------------------------------------------------
# compute_fleet_spare_capacity_kw
# ---------------------------------------------------------------------------


def _span_sums(
    series: pd.Series, start: npt.NDArray[np.intp], stop: npt.NDArray[np.intp]
) -> npt.NDArray[np.float64]:
    """The sum of *series* over each span of rows from *start* up to, not including, *stop*: 0.0 for an empty span."""
    values: npt.NDArray[np.float64] = series.to_numpy(dtype=float)
    cumulative = np.concatenate((np.zeros(1), np.cumsum(values)))
    return np.take(cumulative, stop) - np.take(cumulative, start)


def _home_event_days(
    sim: "SimulationResults",
    battery_config: BatteryConfig,
    floor_kwh: float,
    window: EventWindow,
    baseline: DeliveryBaseline,
) -> pd.DataFrame:
    """One battery home's event days in *window*, indexed by date in date order.

    Columns: first_row and last_row, the day's first and last in-window rows of
    the home's index; avail_kw, its firm spare capacity under *baseline* (kW), by
    :func:`compute_fleet_spare_capacity_kw`'s formulas.  A home whose index the
    window never enters has no event day: the frame is empty.
    """
    index = sim.battery_soc.index
    rows = np.flatnonzero(window.mask(index).to_numpy())
    above_floor = sim.battery_soc.to_numpy(dtype=float) - floor_kwh
    days = (
        pd.DataFrame(
            {
                "above_floor": above_floor[rows],
                "discharge": sim.battery_discharge.to_numpy(dtype=float)[rows],
                "row": rows,
            }
        )
        .groupby(index[rows].date)
        .agg(
            min_above_floor=("above_floor", "min"),
            max_discharge=("discharge", "max"),
            first_row=("row", "min"),
            last_row=("row", "max"),
        )
    )
    match baseline:
        case DeliveryBaseline.OPERATIONAL:
            headroom_kw = battery_config.max_discharge_kw - days["max_discharge"].to_numpy()
            energy_kwh = days["min_above_floor"].to_numpy()
        case DeliveryBaseline.CAPACITY:
            headroom_kw = np.full(len(days), battery_config.max_discharge_kw)
            energy_kwh = above_floor[days["first_row"].to_numpy()]
    avail_kw = np.maximum(0.0, np.minimum(headroom_kw, energy_kwh / window.event_hours))
    return days[["first_row", "last_row"]].assign(avail_kw=avail_kw)


def _home_displaced_self_use(
    sim: "SimulationResults", days: pd.DataFrame, event_hours: float
) -> pd.DataFrame:
    """One battery home's displaced evening self-use on each of its event *days*, as :func:`_home_event_days` gives them, indexed by date.

    Columns: displaced_kwh, and displaced_gbp, its value (£).  A day's span is its
    rows after its last in-window row and before the first later row that
    charges, the next event day's first in-window row or the index's end,
    whichever comes first.  The kWh is ``min(avail_kw × event_hours, the span's
    discharge)``; its value is that kWh at the span's mean tariff, £0 for an empty
    span.

    Raises:
        ValueError: If the home's index has no step length to read the span's
            discharge at (:attr:`SimulationResults.window` refuses it: its rows
            are not evenly spaced, or it has one row and no fixed-duration freq).
    """
    first_rows = days["first_row"].to_numpy()
    last_rows = days["last_row"].to_numpy()
    rows = len(sim.battery_discharge)
    charging = np.flatnonzero(sim.battery_charge.to_numpy(dtype=float) > 0)
    next_charge = np.append(charging, rows)[np.searchsorted(charging, last_rows, side="right")]
    start = last_rows + 1
    stop = np.minimum(next_charge, np.append(first_rows[1:], rows))
    span_rows = stop - start
    discharge_kwh = _span_sums(sim.battery_discharge, start, stop) * sim.window.step_hours
    mean_rate = np.divide(
        _span_sums(sim.tariff_rate, start, stop),
        span_rows,
        out=np.zeros(len(span_rows)),
        where=span_rows > 0,
    )
    displaced_kwh = np.minimum(days["avail_kw"].to_numpy() * event_hours, discharge_kwh)
    return pd.DataFrame(
        {"displaced_kwh": displaced_kwh, "displaced_gbp": displaced_kwh * mean_rate},
        index=days.index,
    )


def _fleet_day_totals(home_days: list[pd.DataFrame], column: str) -> pd.Series:
    """The fleet's total of *column* on each date of *home_days*, each one home's figures per event date, indexed by date: the sum over the homes on the sorted union of their dates, a home lacking a date adding 0 to it."""
    if not home_days:
        return pd.Series(dtype=float)
    return pd.concat([days[column] for days in home_days]).groupby(level=0).sum()


def _fleet_day_sums(home_days: list[pd.DataFrame], column: str) -> tuple[float, ...]:
    """The figures of :func:`_fleet_day_totals`, in date order."""
    return tuple(_fleet_day_totals(home_days, column).tolist())


def _mean_or_zero(values: tuple[float, ...]) -> float:
    """The mean of *values*; 0.0 when there are none."""
    return sum(values) / len(values) if values else 0.0


class _DisplacedSelfUse(NamedTuple):
    """The fleet's evening self-use an event in one window displaces.

    Attributes:
        kwh_per_event: Its mean over the window's event days (kWh).
        gbp_per_year: Its value: the mean over the event days, times the
            window's events per year (£).
    """

    kwh_per_event: float
    gbp_per_year: float


@dataclass(frozen=True, eq=False)
class _PerHomeEventDays:
    """Each battery home's results and its event days in one event window, as :func:`_home_event_days` gives them, in fleet order.

    Compared by identity, since a generated == would compare the homes' frames
    element by element.

    Attributes:
        window: The event window.
        homes: Each battery home's results and its event days in the window.
    """

    window: EventWindow
    homes: tuple[tuple["SimulationResults", pd.DataFrame], ...]

    @property
    def observed(self) -> bool:
        """Whether the window has an event day: some battery home's simulated index enters it."""
        return any(not days.empty for _, days in self.homes)


@dataclass(frozen=True)
class _EventDayTotals:
    """One event window's fleet figure on each of its event days, in date order: its firm spare capacity when the fleet is observed, the delivery metered when it is dispatched.

    The event days are the union of the battery homes' event dates in the window,
    their days in its rows when observed and their drawn days when dispatched; a
    home lacking a date adds 0 to it.

    Attributes:
        window: The event window.
        days: The event days, in date order.
        avail_kw: The fleet's figure on each event day, A(d) or D(d) (kW).
    """

    window: EventWindow
    days: tuple[date, ...]
    avail_kw: tuple[float, ...]

    @classmethod
    def of(cls, event_days: _PerHomeEventDays) -> "_EventDayTotals":
        """Sum *event_days*' avail_kw over its homes on each event day."""
        totals = _fleet_day_totals([days for _, days in event_days.homes], "avail_kw")
        return cls(window=event_days.window, days=tuple(totals.index), avail_kw=tuple(totals.tolist()))

    @property
    def mean_avail_kw(self) -> float:
        """The mean of A(d) over the event days, the capacity the pricing books (kW); 0.0 with no event day."""
        return _mean_or_zero(self.avail_kw)

    def avail_on_share_of_days_kw(self, percent: int) -> float:
        """The capacity available on at least *percent* % of the event days (kW): the ⌈percent·n / 100⌉-th largest of the n values of A(d); 0.0 with no event day.

        The rank is computed in whole numbers, so no rounding of percent·n / 100 can
        move it; an interpolated percentile is never taken.
        """
        if not self.avail_kw:
            return 0.0
        rank = -(-percent * len(self.avail_kw) // 100)
        return sorted(self.avail_kw, reverse=True)[rank - 1]


def _displaced_self_use(event_days: _PerHomeEventDays) -> _DisplacedSelfUse:
    """The fleet's evening self-use an event in *event_days*' window displaces, from each home-day's (:func:`_home_displaced_self_use`); 0.0 each with no event day.

    Only the breakdown computes it: it reads every row of each home's discharge,
    charge and tariff, and its index's step length.

    Raises:
        ValueError: If a battery home's index has no step length.
    """
    if not event_days.observed:
        return _DisplacedSelfUse(kwh_per_event=0.0, gbp_per_year=0.0)
    home_days = [
        _home_displaced_self_use(sim, days, event_days.window.event_hours)
        for sim, days in event_days.homes
    ]
    return _DisplacedSelfUse(
        kwh_per_event=_mean_or_zero(_fleet_day_sums(home_days, "displaced_kwh")),
        gbp_per_year=_mean_or_zero(_fleet_day_sums(home_days, "displaced_gbp"))
        * event_days.window.events_per_year,
    )


def _paid_kw(discharge_kw: npt.NDArray[np.float64], cfg: GridServicesEventsConfig) -> npt.NDArray[np.float64]:
    """Each step's discharge *cfg* pays for (kW): the discharge itself when *cfg* declares no capacity, else capped at the declaration less NGED's clawback (docs/cost-recovery-finance-model.md §8.1)."""
    declared, grace, multiplier = cfg.declared_kw_per_home, cfg.grace_factor, cfg.penalisation_multiplier
    if declared is None or grace is None or multiplier is None:
        return discharge_kw
    delivered_share = discharge_kw / declared
    full_pay_share = 1.0 - grace
    penalisation = np.where(
        delivered_share >= full_pay_share,
        1.0,
        np.maximum(0.0, full_pay_share - multiplier * (full_pay_share - delivered_share)),
    )
    return np.clip(discharge_kw, 0.0, declared) * penalisation


_PaidKw: TypeAlias = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
"""Each step's battery discharge (kW) read as the kW a pricing pays for, as :func:`_paid_kw` reads it under one pricing."""


def _home_window_days(
    sim: "SimulationResults", window: EventWindow, step_hours: float, paid_kw: Optional[_PaidKw] = None
) -> pd.DataFrame:
    """One home's rows in *window*, each lasting *step_hours*, grouped by local date, indexed by date in date order.

    Columns: discharge_kwh, the battery discharge over the day's rows (kWh);
    export_kwh, the battery export over them (kWh), 0 for a home whose results hold
    no ``battery_export``; and, given *paid_kw*, paid_kwh, the discharge it pays
    for over them (kWh).
    """
    index = sim.battery_discharge.index
    rows = np.flatnonzero(window.mask(index).to_numpy())
    discharge_kw = sim.battery_discharge.to_numpy(dtype=float)[rows]
    export_kw = np.zeros(len(rows)) if sim.battery_export is None else sim.battery_export.to_numpy(dtype=float)[rows]
    sums = {"discharge_kwh": discharge_kw * step_hours, "export_kwh": export_kw * step_hours}
    if paid_kw is not None:
        sums["paid_kwh"] = paid_kw(discharge_kw) * step_hours
    return pd.DataFrame(sums).groupby(index[rows].date).sum()


def _battery_export_kwh_per_event(home_days: list[pd.DataFrame], totals: _EventDayTotals) -> float:
    """The mean over *totals*' event days of the battery export in *home_days*, each battery home's rows in its window (:func:`_home_window_days`) (kWh), a home lacking a day adding 0; 0.0 with no event day."""
    fleet_kwh = _fleet_day_totals(home_days, "export_kwh").reindex(list(totals.days), fill_value=0.0)
    return _mean_or_zero(tuple(fleet_kwh.tolist()))


OPERATIONAL_BASELINE_DAYS: int = 10
"""How many of the most recent working days with no event, in the sixty before a drawn day, the operational baseline averages, as P376 BL01 does; docs/cost-recovery-finance-model.md §8.1 gives its provenance and the boundary departure."""

_BL01_LOOKBACK_DAYS = 60
"""How many days before a drawn day P376 BL01 looks back for its baseline days."""

_BL01_FEWEST_WORKING_DAYS = 5
"""The fewest working days P376 BL01 averages: with fewer, B(d) is the drawn day's own N(d)."""

_BL01_NON_WORKING_DAYS = 4
"""How many of the most recent non-working days P376 BL01 ranks for a non-working drawn day, averaging the middle two: with fewer, B(d) is N(d)."""


@dataclass(frozen=True, eq=False)
class _MeteredHome:
    """One dispatched battery home's drawn days and its rows in each event window, read once from its results, in window order.

    Compared by identity, since a generated == would compare the frames.

    Attributes:
        drawn: Each window's days drawn over the home's simulated days (:func:`_drawn_days_by_window`).
        window_days: Each window's rows of the home grouped by date, with the
            discharge its pricing pays for (:func:`_home_window_days`).
        results: The home's results, which only the operational baseline reads
            further, for its net import (:meth:`_HomeNetImport.of`).
        period: The home's simulated period (:attr:`SimulationResults.window`).
    """

    drawn: tuple[tuple[date, ...], ...]
    window_days: tuple[pd.DataFrame, ...]
    results: "SimulationResults"
    period: SimulationWindow


_DrawnHomes: TypeAlias = list[tuple[tuple[date, ...], pd.DataFrame]]
"""Each battery home's drawn days in one event window, and its rows in it grouped by date (:func:`_home_window_days`)."""


def _capacity_window(window: EventWindow, homes: _DrawnHomes) -> _EventDayTotals:
    """*window*'s capacity delivery metered on each of its drawn days, over *homes*.

    A home delivers its paid in-window discharge (:func:`_paid_kw`) over the event's
    hours on each of its drawn days, 0 on one with no in-window row; the fleet's
    D(d) sums the homes on the sorted union of their drawn days, a home lacking a
    day adding 0.
    """
    home_days = [
        (rows["paid_kwh"] / window.event_hours).reindex(list(days), fill_value=0.0).to_frame("delivered_kw")
        for days, rows in homes
    ]
    totals = _fleet_day_totals(home_days, "delivered_kw")
    return _EventDayTotals(window=window, days=tuple(totals.index), avail_kw=tuple(totals.tolist()))


def _daily(series: pd.Series, column: str, how: Literal["mean", "sum"]) -> pd.DataFrame:
    """*series* grouped by local date and aggregated by *how*: a *column* column indexed by date in date order."""
    per_day = series.groupby(series.index.normalize()).agg(how)
    return pd.DataFrame({column: per_day.to_numpy()}, index=per_day.index.date)


@dataclass(frozen=True, eq=False)
class _HomeNetImport:
    """One dispatched battery home's net import on each step and each step's local hour, read once from its results for the operational baseline.

    Compared by identity, since a generated == would compare the arrays.

    Attributes:
        kw: The home's grid_import − grid_export on each step (kW).
        hour: Each step's local hour, in step order.
        period: The home's simulated period (:attr:`SimulationResults.window`).
    """

    kw: pd.Series
    hour: npt.NDArray[np.int32]
    period: SimulationWindow

    @classmethod
    def of(cls, home: _MeteredHome) -> "_HomeNetImport":
        """*home*'s net import, read from its results."""
        sim = home.results
        index = sim.grid_import.index
        kw = sim.grid_import.to_numpy(dtype=float) - sim.grid_export.to_numpy(dtype=float)
        return cls(kw=pd.Series(kw, index=index), hour=index.hour.to_numpy(dtype=np.int32), period=home.period)

    def in_hours_kw(self, hours: tuple[int, ...]) -> pd.DataFrame:
        """The mean net import over the steps whose local hour is among *hours*, on each date (kW), as a net_import_kw column (:func:`_daily`)."""
        return _daily(self.kw[np.isin(self.hour, hours)], "net_import_kw", "mean")

    def whole_day_kwh(self) -> pd.DataFrame:
        """The net import over each whole date (kWh), as a net_import_kwh column (:func:`_daily`)."""
        return _daily(self.kw * self.period.step_hours, "net_import_kwh", "sum")


def _fleet_whole_day_net_import_kwh(homes: tuple[_HomeNetImport, ...]) -> pd.Series:
    """The fleet's net import over each whole date (kWh): Σ_home Σ_rows (grid_import − grid_export)·Δt, a home lacking a date adding 0."""
    return _fleet_day_totals([home.whole_day_kwh() for home in homes], "net_import_kwh")


@dataclass(frozen=True, eq=False)
class _OperationalBaseline:
    """What one event window's operational baseline reads of a dispatched fleet to meter a drawn day's delivery, and the days NESO's DFS baseline (P376 BL01) chooses.

    Compared by identity, since a generated == would compare the Series.

    Attributes:
        net_import_kw: N, the fleet's mean net import over the window's hours on
            each date it simulates, whatever its month or weekday, indexed by date
            in date order (kW).
        quiet_days: The dates of *net_import_kw* that are no window's drawn day,
            in date order.
        first_day: The fleet's first simulated day.
        whole_day_net_import_kwh: The fleet's net import over each whole date
            (:func:`_fleet_whole_day_net_import_kwh`), computed on its first call.
    """

    net_import_kw: pd.Series
    quiet_days: tuple[date, ...]
    first_day: date
    whole_day_net_import_kwh: Callable[[], pd.Series]

    def like_days(self, day: date) -> list[date]:
        """The quiet days of *day*'s kind, in date order: the working days for a working day, else the non-working days other than a clock change."""
        if is_working_day(day):
            return [quiet for quiet in self.quiet_days if is_working_day(quiet)]
        return [quiet for quiet in self.quiet_days if not is_working_day(quiet) and not is_clock_change_day(quiet)]

    def delivered_kw(self, day: date) -> float:
        """D(d) = max(0, B(d) − N(d)) on drawn *day*; 0.0 when it has no row in the window's hours."""
        if day not in self.net_import_kw.index:
            return 0.0
        return max(0.0, self._baseline_kw(day) - float(self.net_import_kw[day]))

    def _baseline_kw(self, day: date) -> float:
        """B(d) for drawn *day*, by its kind's BL01 rule."""
        if is_working_day(day):
            return self._working_day_baseline_kw(day)
        return self._non_working_day_baseline_kw(day)

    def _working_day_baseline_kw(self, day: date) -> float:
        """N's mean over the :data:`OPERATIONAL_BASELINE_DAYS` most recent working days before *day* (:meth:`_recent_like_days`), over all of them from five to nine; N(d) when there are fewer."""
        baseline_days = self._recent_like_days(day, OPERATIONAL_BASELINE_DAYS)
        if len(baseline_days) < _BL01_FEWEST_WORKING_DAYS:
            return float(self.net_import_kw[day])
        return float(self.net_import_kw[baseline_days].mean())

    def _non_working_day_baseline_kw(self, day: date) -> float:
        """N's mean over the middle two, ranked by whole-day net import and then by date, of the four most recent non-working days before *day* (:meth:`_recent_like_days`); N(d) when there are fewer than four."""
        four_days = self._recent_like_days(day, _BL01_NON_WORKING_DAYS)
        if len(four_days) < _BL01_NON_WORKING_DAYS:
            return float(self.net_import_kw[day])
        whole_day_kwh = self.whole_day_net_import_kwh()
        ranked = sorted(four_days, key=lambda like: (float(whole_day_kwh[like]), like))
        return float(self.net_import_kw[ranked[1:-1]].mean())

    def _recent_like_days(self, day: date, count: int) -> list[date]:
        """The *count* most recent like days (:meth:`like_days`) in the sixty days before *day*, in date order; when those sixty reach before the first simulated day, completed to *count* with the nearest after *day*."""
        like_days = self.like_days(day)
        lookback_start = day - timedelta(days=_BL01_LOOKBACK_DAYS)
        recent = [like for like in like_days if lookback_start <= like < day][-count:]
        if lookback_start >= self.first_day:
            return recent
        after = [like for like in like_days if like > day]
        return recent + after[: count - len(recent)]


def _refuse_a_drawn_day_with_no_like_day(
    window: EventWindow, drawn: tuple[date, ...], baseline: _OperationalBaseline
) -> None:
    """Refuse *window* when one of its *drawn* days has no like day (:meth:`_OperationalBaseline.like_days`) anywhere the fleet simulates.

    Raises:
        ConfigurationError: Naming the window, the first such drawn day and its
            kind, the operational delivery baseline and the remedies.
    """
    unbaselined = next((day for day in drawn if not baseline.like_days(day)), None)
    if unbaselined is None:
        return
    kind, like_kind = (
        ("working day", "working day")
        if is_working_day(unbaselined)
        else ("non-working day", "non-working day other than a clock change")
    )
    raise ConfigurationError(
        f"The operational delivery baseline meters event window months={window.months}, "
        f"weekdays={window.weekdays}, hours={window.hours} on each drawn day against the days of its "
        f"kind with no event, but drawn day {unbaselined.isoformat()} is a {kind} and the fleet "
        f"simulates no {like_kind} with no event to baseline it on: simulate more days, "
        "or measure delivery against the capacity delivery baseline"
    )


def _operational_window(
    window: EventWindow,
    drawn: tuple[date, ...],
    homes: tuple[_HomeNetImport, ...],
    event_days: frozenset[date],
    whole_day_net_import_kwh: Callable[[], pd.Series],
) -> _EventDayTotals:
    """*window*'s operational delivery metered on each of its *drawn* days, over *homes*.

    N(b) sums the homes' mean net import over the rows of date *b* in the window's
    hours, whatever its month or weekday, a home lacking a date adding 0.  B(d) is
    N's mean over the days NESO's DFS baseline (P376 BL01) chooses among the dates
    that are none of *event_days*, every window's drawn days
    (:class:`_OperationalBaseline`).  A drawn day delivers ``max(0, B(d) − N(d))``,
    0 on one with no row in the window's hours.

    Raises:
        ConfigurationError: As :func:`_refuse_a_drawn_day_with_no_like_day` does.
    """
    if not drawn:
        return _EventDayTotals(window=window, days=(), avail_kw=())
    net_import = _fleet_day_totals([home.in_hours_kw(window.hours) for home in homes], "net_import_kw")
    baseline = _OperationalBaseline(
        net_import_kw=net_import,
        quiet_days=tuple(day for day in net_import.index if day not in event_days),
        first_day=min(home.period.first_day for home in homes),
        whole_day_net_import_kwh=whole_day_net_import_kwh,
    )
    _refuse_a_drawn_day_with_no_like_day(window, drawn, baseline)
    return _EventDayTotals(window=window, days=drawn, avail_kw=tuple(map(baseline.delivered_kw, drawn)))


def _metered_homes(
    fleet_results: "FleetResults",
    battery_homes: list[tuple["SimulationResults", BatteryConfig]],
    cfg: GridServicesEventsConfig,
) -> tuple[_MeteredHome, ...]:
    """Each of *battery_homes*' drawn days and rows in each of *cfg*'s windows, with its results and its period (:class:`_MeteredHome`), each home's results' window read once, after refusing a battery home enrolled otherwise.

    A home's drawn days are :func:`_drawn_days_by_window` over its results' days,
    the days it was enrolled on, which it must carry as :func:`_enrolled_windows`
    gives them.

    Raises:
        ValueError: If a battery home's index has no step length (:attr:`SimulationResults.window`).
        ConfigurationError: As :func:`_refuse_event_windows_the_participation_does_not_give` does.
    """
    periods = [sim.window for sim, _ in battery_homes]
    drawn = [_drawn_days_by_window(cfg, period) for period in periods]
    _refuse_event_windows_the_participation_does_not_give(
        fleet_results, cfg, [_enrolled_windows(cfg, days) for days in drawn]
    )
    paid_kw = partial(_paid_kw, cfg=cfg)
    return tuple(
        _MeteredHome(
            drawn=days,
            window_days=tuple(_home_window_days(sim, window, period.step_hours, paid_kw) for window in cfg.event_windows),
            results=sim,
            period=period,
        )
        for (sim, _), period, days in zip(battery_homes, periods, drawn, strict=True)
    )


def _metered_totals(
    metered_homes: tuple[_MeteredHome, ...], cfg: GridServicesEventsConfig, baseline: DeliveryBaseline
) -> tuple[_EventDayTotals, ...]:
    """Each of *cfg*'s windows' delivery metered on its drawn days over *metered_homes* under *baseline*, in window order."""
    match baseline:
        case DeliveryBaseline.CAPACITY:
            return tuple(
                _capacity_window(window, [(home.drawn[position], home.window_days[position]) for home in metered_homes])
                for position, window in enumerate(cfg.event_windows)
            )
        case DeliveryBaseline.OPERATIONAL:
            event_days = frozenset(day for home in metered_homes for days in home.drawn for day in days)
            net_imports = tuple(map(_HomeNetImport.of, metered_homes))
            whole_day_net_import_kwh = cache(partial(_fleet_whole_day_net_import_kwh, net_imports))
            return tuple(
                _operational_window(
                    window,
                    tuple(sorted({day for home in metered_homes for day in home.drawn[position]})),
                    net_imports,
                    event_days,
                    whole_day_net_import_kwh,
                )
                for position, window in enumerate(cfg.event_windows)
            )


def _per_home_event_days(
    battery_homes: list[tuple["SimulationResults", BatteryConfig]],
    windows: tuple[EventWindow, ...],
    baseline: DeliveryBaseline,
) -> tuple[_PerHomeEventDays, ...]:
    """Each of *windows*' battery homes' event days over *battery_homes* under *baseline*, in window order.

    The formulas are :func:`compute_fleet_spare_capacity_kw`'s.
    """
    # A battery's SOC floor depends on its configuration alone: computed once, not per window.
    floors = [
        (sim, battery_config, battery_config.soc_envelope().min_soc_kwh)
        for sim, battery_config in battery_homes
    ]
    return tuple(
        _PerHomeEventDays(
            window,
            tuple(
                (sim, _home_event_days(sim, battery_config, floor_kwh, window, baseline))
                for sim, battery_config, floor_kwh in floors
            ),
        )
        for window in windows
    )


def compute_fleet_spare_capacity_kw(
    fleet_results: "FleetResults",
    windows: tuple["EventWindow", ...],
    delivery_baseline: str = "operational",
) -> tuple[float, ...]:
    """Compute firm spare dispatchable battery capacity (kW) per event window: the mean over its event days of the fleet's daily firm spare capacity.

    The capacity is derived solely from observable per-timestep SOC and net
    discharge series — no purpose-attribution of the underlying dispatch is
    required.  An event day of window *w* is a calendar date, in the home's index's
    own timezone, holding at least one of *w*'s timesteps.

    **Formula** (per battery home, per event day *d* of window *w*, with
    ``P = max_discharge_kw``, ``floor = battery_config.soc_envelope().min_soc_kwh`` and
    ``h = w.event_hours``):

    .. code-block:: text

        operational:  avail(home, d) = max(0, min(P − max_{t∈d∩w} discharge(t),
                                                  min_{t∈d∩w}(soc(t) − floor) / h))
        capacity:     avail(home, d) = max(0, min(P, (soc(t₀) − floor) / h)),
                      t₀ the first timestep of d in w
        A(d)        = Σ_home avail(home, d)
        avail(w)    = mean over w's event days d of A(d)

    *delivery_baseline* chooses the formula: ``"operational"`` counts the increment
    above the battery's own discharge, as NESO's DFS measures delivery;
    ``"capacity"`` counts the battery's whole window discharge, as NGED baselines
    domestic storage (:class:`DeliveryBaseline`).

    On every event day the ``max(0, min(...))`` expression satisfies:

    * **I1** — the capacity is ≥ 0.
    * **I2** — firmness: it is within that day's inverter headroom throughout the
      window and within that day's energy above the floor over ``event_hours``.

    **Skips** (contribute 0):

    * Homes with ``battery_config is None`` (PV-only homes in a heterogeneous
      fleet) — skipped entirely; they have no battery to dispatch.
    * A date a home's index lacks — the home adds 0 to that date's A(d).  A window
      no home's index enters has no event day and gives 0.0.

    Args:
        fleet_results: Simulation results for the fleet.  Accessed via
            ``fleet_results.per_home_results`` and ``fleet_results.home_configs``.
        windows: Tuple of :class:`EventWindow` objects; order is preserved in
            the output.
        delivery_baseline: How an event's delivery is measured, a
            :class:`DeliveryBaseline` value: ``"operational"`` (the default) or
            ``"capacity"``.

    Returns:
        A :class:`tuple` of :class:`float` with one entry per window (in input
        order): the mean over the window's event days of the fleet's daily firm
        spare capacity, in kW.

    Raises:
        ConfigurationError: If *delivery_baseline* is not a baseline (a ValueError).
    """
    baseline = DeliveryBaseline.parse(delivery_baseline, what="delivery_baseline")
    return tuple(
        _EventDayTotals.of(event_days).mean_avail_kw
        for event_days in _per_home_event_days(_battery_homes(fleet_results), windows, baseline)
    )


# ---------------------------------------------------------------------------
# GridServicesAtEvents
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridServicesAtEvents:
    """Banded availability + utilisation income breakdown from a grid-services event model.

    Returned by :func:`compute_grid_services_at_events`.  All income figures are
    **net** of the aggregator share: the CBS's grid-services revenue, which
    :func:`~solar_challenge.projection.project_multi_year` books into fleet revenue.

    Attributes:
        annual_income_gbp: Total annual grid-services income across all event
            windows (£/year).  Equals ``sum(per_window_income_gbp)``.
        per_window_avail_kw: Per-window capacity booked (kW): the mean over the
            window's event days of the fleet's daily total, in the same order as
            the :attr:`GridServicesEventsConfig.event_windows` tuple.  For an
            observed fleet it is the firm spare dispatchable capacity
            :func:`compute_fleet_spare_capacity_kw` gives for the same fleet,
            windows and delivery baseline; for a dispatched fleet, the delivery
            metered on its drawn event days, paid delivery when its configuration
            declares a capacity per battery home.
        per_window_income_gbp: Per-window net income (£), in window order.
            Each entry is the net (post-aggregator-share) availability +
            utilisation income for that window.
        per_window_avail_p50_kw: Per-window capacity available on at least 50%
            of event days (kW), in window order: the ⌈0.5·n⌉-th largest of the
            window's n fleet daily totals; 0.0 for a window with no event day.
        per_window_avail_p90_kw: Per-window capacity available on at least 90%
            of event days (kW), in window order: the ⌈0.9·n⌉-th largest fleet
            daily total; 0.0 for a window with no event day.
        per_window_displaced_self_use_kwh_per_event: Per-window evening
            self-use an event displaces (kWh), in window order: per home and
            event day, ``min(avail × event_hours, the discharge after the window
            until the next recharge, the next event day's window or the index
            end)``, summed over homes and averaged over event days.  A reported
            figure: neither *annual_income_gbp* nor *per_window_income_gbp*
            subtracts it.
        per_window_displaced_import_gbp_per_year: Per-window value of that
            displaced self-use (£/year), in window order: each home-day's
            displaced kWh at the mean tariff over its span, summed over homes,
            averaged over event days and multiplied by ``events_per_year``.  A
            home simulated without a tariff (``tariff_rate`` 0) adds £0, and one
            whose import price is below 0 over its span adds a value below 0.
            The householders import it; neither income figure subtracts it.
        per_window_battery_export_kwh_per_event: Per-window battery export an
            event holds (kWh), in window order: the battery homes' battery
            export over the window's rows on each event day, summed over homes
            and averaged over event days; a home whose results hold no
            ``battery_export`` adds 0, and a window with no event day gives 0.0.

    The two displaced-self-use fields are reported together or not at all: each
    holds one entry per event window, or both are empty, ``()``, the breakdown's
    one "not reported".  Every other per-window field holds one entry per event
    window.

    Construction raises ValueError for a breakdown of no event window, a
    displaced-self-use field empty while the other is not, a per-window field
    otherwise without one entry per event window, a NaN figure, a capacity,
    energy or income below 0, and an *annual_income_gbp* that is not
    ``sum(per_window_income_gbp)``.
    Consumers must NOT re-apply ``(1 - aggregator_share)`` to the per-window
    tuple — it has already been applied.
    """

    annual_income_gbp: float
    per_window_avail_kw: tuple[float, ...]
    per_window_income_gbp: tuple[float, ...]
    per_window_avail_p50_kw: tuple[float, ...]
    per_window_avail_p90_kw: tuple[float, ...]
    per_window_displaced_self_use_kwh_per_event: tuple[float, ...]
    per_window_displaced_import_gbp_per_year: tuple[float, ...]
    per_window_battery_export_kwh_per_event: tuple[float, ...]

    def __post_init__(self) -> None:
        """Refuse no event window, a half-reported displaced self-use, a per-window field otherwise without one entry per window, a NaN figure, a capacity, energy or income below 0, and a total other than the window sum."""
        windows = len(self.per_window_avail_kw)
        if windows == 0:
            raise ValueError(
                "GridServicesAtEvents prices at least one event window, as GridServicesEventsConfig requires: "
                f"got per_window_avail_kw={self.per_window_avail_kw!r}"
            )
        displaced = {name: getattr(self, name) for name in _DISPLACED_SELF_USE_FIELDS}
        if any(displaced.values()) and not all(displaced.values()):
            raise ValueError(
                "GridServicesAtEvents reports its displaced self-use in both its fields, or in neither, each () "
                f"when it is not reported: got {', '.join(f'{name}={entries!r}' for name, entries in displaced.items())}"
            )
        reported = [name for name in _PER_WINDOW_FIELDS if name not in displaced or any(displaced.values())]
        misfits = [f"{name}={entries!r}" for name in reported if len(entries := getattr(self, name)) != windows]
        if misfits:
            raise ValueError(
                f"GridServicesAtEvents holds one entry per event window in each per-window field, {windows} as "
                f"per_window_avail_kw={self.per_window_avail_kw!r} does: got {', '.join(misfits)}"
            )
        figures = [("annual_income_gbp", "annual_income_gbp", self.annual_income_gbp)] + [
            (name, f"{name}[{index}]", value)
            for name in _PER_WINDOW_FIELDS
            for index, value in enumerate(getattr(self, name))
        ]
        refused = [
            f"{label}={value!r}"
            for name, label, value in figures
            if math.isnan(value) or (value < 0.0 and name not in _IMPORT_PRICE_SIGNED_FIELDS)
        ]
        if refused:
            raise ValueError(
                "GridServicesAtEvents' figures are each a number, its capacities, energies and incomes each at "
                f"least 0: got {', '.join(refused)}"
            )
        total = sum(self.per_window_income_gbp)
        if self.annual_income_gbp != total:
            raise ValueError(
                f"GridServicesAtEvents.annual_income_gbp must be sum(per_window_income_gbp), {total!r} for "
                f"{self.per_window_income_gbp!r}, got {self.annual_income_gbp!r}"
            )


_PER_WINDOW_FIELDS = tuple(field.name for field in fields(GridServicesAtEvents) if field.name != "annual_income_gbp")
_IMPORT_PRICE_SIGNED_FIELDS = frozenset({"per_window_displaced_import_gbp_per_year"})
_DISPLACED_SELF_USE_FIELDS = ("per_window_displaced_self_use_kwh_per_event", "per_window_displaced_import_gbp_per_year")


# ---------------------------------------------------------------------------
# compute_grid_services_at_events
# ---------------------------------------------------------------------------


def _warn_unpriced_windows(
    battery_homes: list[tuple["SimulationResults", BatteryConfig]],
    per_window_totals: tuple[_EventDayTotals, ...],
) -> None:
    """Issue one UserWarning for each window of *per_window_totals* with no event day: no battery home's simulated index enters it, or, dispatched, it draws no day of their simulated days.

    Such a window contributes £0.  A fleet without a battery home has nothing to
    price and does not warn.  The warning is attributed to the caller of the
    public pricing that reached it through :func:`_priced_windows`:
    :func:`compute_grid_services_at_events` or
    :meth:`GridServicesEventsConfig.annual_income_gbp`.  Its text names only the
    window and the span of the battery homes' indices.
    """
    unobserved = [totals.window for totals in per_window_totals if not totals.days]
    if not battery_homes or not unobserved:
        return
    first = min(sim.battery_soc.index.min() for sim, _ in battery_homes)
    last = max(sim.battery_soc.index.max() for sim, _ in battery_homes)
    for window in unobserved:
        warnings.warn(
            f"Event window months={window.months}, weekdays={window.weekdays}, "
            f"hours={window.hours} has no timestep in the fleet's simulated index, "
            f"{first} to {last}, so it contributes £0 to the capacity-at-events income",
            UserWarning,
            stacklevel=4,
        )


def _described_windows(windows: tuple[EventDischargeWindow, ...]) -> str:
    """*windows* in words: each window's days as ISO dates at its hours, or no event window."""
    if not windows:
        return "no event window"
    return "; ".join(
        f"{', '.join(day.isoformat() for day in window.days)} at hours {', '.join(map(str, window.hours))}"
        for window in windows
    )


def _refuse_event_windows_the_participation_does_not_give(
    fleet_results: "FleetResults",
    cfg: "GridServicesEventsConfig",
    expected: list[tuple[EventDischargeWindow, ...]],
) -> None:
    """Refuse the first battery home of *fleet_results* whose battery carries other event windows than its entry of *expected*, the windows *cfg*'s participation gives each battery home, in fleet order.

    An observed fleet's battery homes carry none, which reads no step length; a
    dispatched fleet's carry :func:`enrolled_event_windows` over their results' days.

    Raises:
        ConfigurationError: Naming the participation, the home's position and name,
            and the windows expected and found, as ISO dates at their hours.
    """
    observed = cfg.participation is EventParticipation.OBSERVED
    battery_homes = [
        (position, home, battery)
        for position, home in enumerate(fleet_results.home_configs)
        if (battery := home.battery_config) is not None
    ]
    for (position, home, battery), home_expected in zip(battery_homes, expected, strict=True):
        found = battery.event_discharge
        if found != home_expected:
            raise ConfigurationError(
                f"GridServicesEventsConfig.participation is {cfg.participation}, so pricing expects each battery "
                f"home to carry {'no event window' if observed else 'the event windows enrolment gives over its simulated days'}, "
                "as pricing and enrolment must agree on the event days "
                "(docs/prds/event-dispatch-and-battery-sizing.md §5.5): "
                f"home {position} {home.name!r} expects {_described_windows(home_expected)} "
                f"and carries {_described_windows(found)}"
            )


@dataclass(frozen=True, eq=False)
class _PricedWindows:
    """What a pricing of a fleet reads of each of its configuration's event windows, in window order.

    Compared by identity, since a generated == would compare the homes' frames.

    Attributes:
        battery_homes: The fleet's battery homes, as :func:`_battery_homes` gives them.
        totals: Each window's fleet figure on each of its event days.
        observed_event_days: Each window's per-home event days when the fleet is
            observed, which its displaced self-use is computed from; None when it is
            dispatched, whose simulated grid import already holds what its events caused.
        metered_homes: Each battery home's drawn days and rows in each window when
            the fleet is dispatched, which its delivery was metered from; None when
            it is observed, whose pricing reads no step length.
    """

    battery_homes: list[tuple["SimulationResults", BatteryConfig]]
    totals: tuple[_EventDayTotals, ...]
    observed_event_days: Optional[tuple[_PerHomeEventDays, ...]]
    metered_homes: Optional[tuple[_MeteredHome, ...]]

    def displaced_self_use(self) -> tuple[_DisplacedSelfUse, ...]:
        """Each window's displaced self-use when the fleet is observed (:func:`_displaced_self_use`); none when it is dispatched."""
        if self.observed_event_days is None:
            return ()
        return tuple(_displaced_self_use(event_days) for event_days in self.observed_event_days)

    def battery_export_kwh_per_event(self) -> tuple[float, ...]:
        """Each window's battery export per event (:func:`_battery_export_kwh_per_event`), from the rows its delivery was metered from when the fleet is dispatched, and from its rows read here, at each home's step length, when it is observed.

        Raises:
            ValueError: If, observed, a battery home's index has no step length
                (:attr:`SimulationResults.window`).
        """
        if self.metered_homes is None:
            steps = [sim.window.step_hours for sim, _ in self.battery_homes]
            per_window = [
                [_home_window_days(sim, totals.window, step) for (sim, _), step in zip(self.battery_homes, steps, strict=True)]
                for totals in self.totals
            ]
        else:
            per_window = [[home.window_days[position] for home in self.metered_homes] for position in range(len(self.totals))]
        return tuple(
            _battery_export_kwh_per_event(home_days, totals) for home_days, totals in zip(per_window, self.totals, strict=True)
        )


def _priced_windows(fleet_results: "FleetResults", cfg: "GridServicesEventsConfig") -> _PricedWindows:
    """What *cfg* prices of *fleet_results* in each of its event windows, in window order.

    The fleet is first checked by
    :func:`_refuse_event_windows_the_participation_does_not_give`.  Observed, each
    window's totals are its firm spare capacity under *cfg*'s delivery baseline;
    dispatched, the delivery metered on its drawn days (:func:`_metered_totals`)
    from each battery home's rows, read once (:func:`_metered_homes`).  Each window
    with no event day is warned of (:func:`_warn_unpriced_windows`).
    """
    battery_homes = _battery_homes(fleet_results)
    baseline = DeliveryBaseline.parse(
        cfg.delivery_baseline, what="GridServicesEventsConfig.delivery_baseline"
    )
    match cfg.participation:
        case EventParticipation.DISPATCHED:
            metered_homes = _metered_homes(fleet_results, battery_homes, cfg)
            priced = _PricedWindows(
                battery_homes, _metered_totals(metered_homes, cfg, baseline), None, metered_homes
            )
        case EventParticipation.OBSERVED:
            _refuse_event_windows_the_participation_does_not_give(fleet_results, cfg, [() for _ in battery_homes])
            event_days = _per_home_event_days(battery_homes, cfg.event_windows, baseline)
            priced = _PricedWindows(battery_homes, tuple(map(_EventDayTotals.of, event_days)), event_days, None)
    _warn_unpriced_windows(battery_homes, priced.totals)
    return priced


def _net_income_per_window_gbp(
    cfg: "GridServicesEventsConfig", per_window_totals: tuple[_EventDayTotals, ...]
) -> tuple[float, ...]:
    """The net income *cfg* prices each window of *per_window_totals* at, booking its mean firm capacity (£ a year), in window order: :func:`compute_grid_services_at_events`' rates and formula."""
    band = resolve_grid_services_rate_band(cfg.band)

    # Override precedence: use cfg field if explicitly set, else fall back to band.
    avail_rate = (
        cfg.availability_gbp_per_kw_per_event
        if cfg.availability_gbp_per_kw_per_event is not None
        else band.availability_gbp_per_kw_per_event
    )
    util_rate = (
        cfg.utilisation_gbp_per_mwh
        if cfg.utilisation_gbp_per_mwh is not None
        else band.utilisation_gbp_per_mwh
    )

    per_window_net: list[float] = []
    for totals in per_window_totals:
        window, avail = totals.window, totals.mean_avail_kw
        avail_income = avail * avail_rate * window.events_per_year
        util_income = (
            avail
            * cfg.utilisation_factor
            * window.event_hours
            * (util_rate / 1000.0)
            * window.events_per_year
        )
        gross = avail_income + util_income
        per_window_net.append(gross * (1.0 - cfg.aggregator_share))
    return tuple(per_window_net)


def compute_grid_services_at_events(
    fleet_results: "FleetResults",
    cfg: "GridServicesEventsConfig",
) -> GridServicesAtEvents:
    """Compute banded availability + utilisation income from grid-services events.

    Applies the capacity-at-events pricing formula per event window to the
    capacity it books, the mean over the window's event days of the fleet's daily
    figure, at the rates from :data:`GRID_SERVICES_RATE_BANDS` (resolved via
    *cfg.band*).  The figure depends on *cfg.participation*:

    * observed — the firm spare capacity from
      :func:`compute_fleet_spare_capacity_kw` under *cfg.delivery_baseline*, on
      each day the window's rows enter;
    * dispatched — the delivery metered on each of the window's drawn days, the
      days :func:`enrolled_event_windows` enrolled the battery homes on.  Under
      the capacity baseline, ``D(d) = Σ_home Σ_{t∈d∩w} discharge(t)·Δt / h``, or
      ``paid(t)`` in place of ``discharge(t)`` when *cfg* declares a capacity per
      battery home, each step capped at it less NGED's clawback
      (docs/cost-recovery-finance-model.md §8.1); under the operational
      baseline, ``D(d) = max(0, B(d) − N(d))``, where
      ``N(b) = Σ_home mean_{t∈b, hour(t)∈w.hours}(grid_import − grid_export)``
      on any simulated date *b*, and ``B(d)`` is N's mean over the days NESO's
      DFS baseline (P376 BL01) chooses among the days with no event of any
      window in the sixty before *d*.  For a working *d*, those are the
      :data:`OPERATIONAL_BASELINE_DAYS` most recent working days, all of them
      when there are five to nine, and ``B(d) = N(d)`` when there are fewer.
      For a non-working *d*, they are the middle two, by the fleet's whole-day
      net import, of the four most recent non-working days other than a clock
      change, and ``B(d) = N(d)`` when there are fewer than four.  When those
      sixty days reach before the fleet's first simulated day, the days before
      *d* are first completed with the nearest after it.

    **Rate resolution** (override precedence):

    .. code-block:: text

        avail_rate = cfg.availability_gbp_per_kw_per_event   if not None
                   else band.availability_gbp_per_kw_per_event
        util_rate  = cfg.utilisation_gbp_per_mwh             if not None
                   else band.utilisation_gbp_per_mwh

    Each rate field can be overridden independently; a ``None`` field falls back
    to the band value resolved via *cfg.band*.

    **Formula** (per window *w* with firm spare capacity *avail_kW*):

    .. code-block:: text

        avail_income = avail * avail_rate * w.events_per_year
        util_income  = avail * cfg.utilisation_factor * w.event_hours
                       * (util_rate / 1000.0) * w.events_per_year
        gross_w      = avail_income + util_income
        net_w        = gross_w * (1.0 - cfg.aggregator_share)

    The per-window income is **net** of the aggregator share.  Consumers must
    NOT re-apply ``(1 - aggregator_share)`` — see
    :class:`GridServicesAtEvents`.

    A window with no event day, which no battery home's simulated index enters
    or, dispatched, which draws no day of it, contributes £0 and is named in a
    ``UserWarning``, once per call.

    Args:
        fleet_results: Simulation results for the fleet.
        cfg: Grid-services configuration (band, event windows, aggregator share,
            utilisation factor, optional rate overrides).

    Returns:
        A :class:`GridServicesAtEvents` with:

        - ``per_window_avail_kw`` — the capacity booked per window: firm spare
          capacity (from :func:`compute_fleet_spare_capacity_kw`) when observed,
          metered delivery when dispatched.
        - ``per_window_income_gbp`` — net income per window (in window order).
        - ``annual_income_gbp`` — sum of per-window net income.
        - ``per_window_avail_p50_kw`` and ``per_window_avail_p90_kw`` — the
          capacity available on at least 50% and 90% of each window's event days.
        - ``per_window_displaced_self_use_kwh_per_event`` and
          ``per_window_displaced_import_gbp_per_year`` — the evening self-use an
          event displaces and its value, reported beside the income, which is
          gross of them; both ``()``, not reported, when dispatched, since the
          run's simulated grid import already holds what its events caused.
        - ``per_window_battery_export_kwh_per_event`` — the battery export an
          event's window holds, the mean over the window's event days.

    Raises:
        ConfigurationError: If a battery home's battery carries other event windows
            than *cfg.participation* gives it: none when observed, and
            :func:`enrolled_event_windows` over the home's simulated days when
            dispatched.  The message names the participation, the home's position
            and name, and the days expected and found.  Or if, dispatched under the
            operational baseline, a window draws a working day and the fleet
            simulates no working day without an event, or a non-working day and
            it simulates no non-working day other than a clock change without an
            event, to baseline it on, naming the window, the first such drawn
            day and its kind.
        ValueError: If a battery home's index has no step length to read its
            displaced self-use at (:attr:`SimulationResults.window` refuses it:
            its rows are not evenly spaced, or it has one row and no
            fixed-duration freq), or, dispatched, to meter its delivery at.
            :func:`compute_fleet_spare_capacity_kw` and an observed
            :meth:`GridServicesEventsConfig.annual_income_gbp`, which report no
            displaced self-use, read no step length.  Or if a battery home's
            ``battery_discharge`` below 0 after an event window makes a
            displaced self-use below 0, which :class:`GridServicesAtEvents`
            refuses.
    """
    priced = _priced_windows(fleet_results, cfg)
    per_window_totals = priced.totals
    per_window_net = _net_income_per_window_gbp(cfg, per_window_totals)
    displaced = priced.displaced_self_use()
    return GridServicesAtEvents(
        annual_income_gbp=float(sum(per_window_net)),
        per_window_avail_kw=tuple(totals.mean_avail_kw for totals in per_window_totals),
        per_window_income_gbp=per_window_net,
        per_window_avail_p50_kw=tuple(
            totals.avail_on_share_of_days_kw(50) for totals in per_window_totals
        ),
        per_window_avail_p90_kw=tuple(
            totals.avail_on_share_of_days_kw(90) for totals in per_window_totals
        ),
        per_window_displaced_self_use_kwh_per_event=tuple(
            window_displaced.kwh_per_event for window_displaced in displaced
        ),
        per_window_displaced_import_gbp_per_year=tuple(
            window_displaced.gbp_per_year for window_displaced in displaced
        ),
        per_window_battery_export_kwh_per_event=priced.battery_export_kwh_per_event(),
    )
