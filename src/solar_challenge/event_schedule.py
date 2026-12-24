# SPDX-License-Identifier: AGPL-3.0-or-later
"""When grid-services events can fall, and which days of a simulated period a seed draws for them.

:class:`EventWindow` says when an event window's events can fall (its months, weekdays and
hours) and how many fall a year, for how long; :data:`DEFAULT_EVENT_WINDOWS` is the default
winter-weekday-evening schedule; :func:`drawn_event_days` draws, with a seed, the days of a
simulated period on which a window's events fall.

:mod:`solar_challenge.gridservices`, above this module, prices the events: what a fleet is
paid for its capacity and delivery in these windows.
"""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pandas as pd

from solar_challenge.dispatch import as_event_days
from solar_challenge.errors import ConfigurationError
from solar_challenge.number_fields import (
    NON_NEGATIVE,
    POSITIVE,
    Interval,
    as_finite_float,
    as_whole_number,
    as_whole_numbers,
    read_field,
)


# ---------------------------------------------------------------------------
# EventWindow
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventWindow:
    """Schedule descriptor for grid-service events.

    Specifies *when* capacity-at-events payments can be earned: the set of
    eligible calendar months, week-days (ISO Monday=0), and clock hours, plus
    aggregate statistics used by the capacity-at-events income formula.

    months, weekdays and hours are each read as a tuple of whole numbers, so a
    list is held as the tuple of its elements.

    Attributes:
        months: Tuple of eligible months (1=Jan … 12=Dec).
        weekdays: Tuple of eligible weekdays (0=Mon … 6=Sun).
        hours: Tuple of eligible hours (0 … 23); uses 24-hour clock, so
            ``hours=(16, 17, 18)`` selects 16:xx, 17:xx, and 18:xx only
            (19:00 is excluded).
        events_per_year: Expected number of activation events per year, a
            whole number greater than 0.
        event_hours: Duration of each activation event in hours, a finite
            number greater than 0.
    """

    months: tuple[int, ...]
    weekdays: tuple[int, ...]
    hours: tuple[int, ...]
    events_per_year: int
    event_hours: float

    def __post_init__(self) -> None:
        """Read every field through number_fields, holding what it read, then refuse an empty months, weekdays or hours, raising ConfigurationError."""
        read_field(self, "months", as_whole_numbers, Interval(1, 12))
        read_field(self, "weekdays", as_whole_numbers, Interval(0, 6))
        read_field(self, "hours", as_whole_numbers, Interval(0, 23))
        read_field(self, "events_per_year", as_whole_number, POSITIVE)
        read_field(self, "event_hours", as_finite_float, POSITIVE)
        if not self.months:
            raise ConfigurationError("EventWindow.months must be a non-empty tuple")
        if not self.weekdays:
            raise ConfigurationError("EventWindow.weekdays must be a non-empty tuple")
        if not self.hours:
            raise ConfigurationError("EventWindow.hours must be a non-empty tuple")

    def mask(self, index: pd.DatetimeIndex) -> pd.Series:
        """Return a boolean Series selecting in-window timesteps.

        Args:
            index: DatetimeIndex (may be tz-aware or tz-naive).

        Returns:
            A :class:`pandas.Series` of dtype ``bool`` aligned to *index*,
            where ``True`` marks every timestep whose month, weekday, and hour
            all fall within the window's eligible sets.
        """
        arr = (
            index.month.isin(self.months)
            & index.day_of_week.isin(self.weekdays)
            & index.hour.isin(self.hours)
        )
        return pd.Series(arr, index=index)


# ---------------------------------------------------------------------------
# DEFAULT_EVENT_WINDOWS
# ---------------------------------------------------------------------------

# PRD open-Q4: default event schedule.
# Single winter-weekday-16:00-19:00 window per the PRD default.
DEFAULT_EVENT_WINDOWS: tuple["EventWindow", ...] = (
    EventWindow(
        months=(11, 12, 1, 2),
        weekdays=(0, 1, 2, 3, 4),
        hours=(16, 17, 18),
        events_per_year=12,
        event_hours=3.0,
    ),
)


# ---------------------------------------------------------------------------
# The days of a period an event window's events fall on
# ---------------------------------------------------------------------------


def drawn_event_days(window: EventWindow, days: Iterable[date], seed: int, *, position: int) -> tuple[date, ...]:
    """The days of *days* on which *window*'s events fall, drawn with *seed* for the window at *position* in its event_windows.

    A day is eligible when its month is one of the window's months and its weekday one
    of its weekdays, Monday 0, as :meth:`EventWindow.mask` reads them.  The count is the
    window's events_per_year times the share of each calendar year's eligible days that
    *days* holds, computed exactly and rounded half up, then at least 1 when any day is
    eligible and at most the eligible days.  *days* is read as a set of dates, so neither
    their order nor a repeat changes the draw.

    The same arguments draw the same days, from a generator of the draw's own seeded by
    *seed* and *position*: no home's random stream, nor either global generator, is read
    or advanced.

    Returns:
        The drawn dates, sorted; none when no day of *days* is eligible.

    Raises:
        ConfigurationError: If an element of *days* is not exactly a date, naming
            ``days[i]``; or if *seed* or *position* is not a whole number of at least 0,
            naming it.
    """
    eligible = _eligible_days(window, as_event_days(days, "days"))
    generator = np.random.default_rng(
        [as_whole_number(seed, "seed", NON_NEGATIVE), as_whole_number(position, "position", NON_NEGATIVE)]
    )
    chosen = generator.choice(len(eligible), size=_event_day_count(window, eligible), replace=False)
    return tuple(sorted(eligible[int(index)] for index in chosen))


def _is_eligible(window: EventWindow, day: date) -> bool:
    """Whether *day*'s month and weekday are among *window*'s."""
    return day.month in window.months and day.weekday() in window.weekdays


def _eligible_days(window: EventWindow, days: tuple[date, ...]) -> tuple[date, ...]:
    """The distinct days of *days* that *window* is eligible on, sorted."""
    return tuple(sorted({day for day in days if _is_eligible(window, day)}))


def _eligible_day_count_of_year(window: EventWindow, year: int) -> int:
    """How many days of calendar *year* *window* is eligible on."""
    first = date(year, 1, 1)
    return sum(
        _is_eligible(window, first + timedelta(days=offset))
        for offset in range((date(year, 12, 31) - first).days + 1)
    )


def _event_day_count(window: EventWindow, eligible: tuple[date, ...]) -> int:
    """How many of *eligible*, *window*'s distinct eligible days, its events fall on, as :func:`drawn_event_days` counts them."""
    if not eligible:
        return 0
    share = sum(
        (
            Fraction(count, _eligible_day_count_of_year(window, year))
            for year, count in Counter(day.year for day in eligible).items()
        ),
        start=Fraction(0),
    )
    rounded_half_up = math.floor(window.events_per_year * share + Fraction(1, 2))
    return min(max(1, rounded_half_up), len(eligible))
