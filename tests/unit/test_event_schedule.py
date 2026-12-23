# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for solar_challenge.event_schedule: EventWindow, DEFAULT_EVENT_WINDOWS and drawn_event_days.

EventWindow says when grid-services events can fall; drawn_event_days draws an event window's days over a
simulated period with a seed. The draw counts a window's events in proportion to the share of each calendar
year's eligible days the period holds, rounded half up and kept between 1 and the eligible days, and picks them
with a generator of its own. The tests assert those properties, never the dates a seed picks, so they hold
whatever stream numpy's generator gives.

The schedule sits below solar_challenge.gridservices, which prices the events: importing it never loads the
pricing.
"""

import dataclasses
import pickle
import random
import warnings
from collections.abc import Iterator
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from solar_challenge.errors import ConfigurationError
from solar_challenge.event_schedule import DEFAULT_EVENT_WINDOWS, EventWindow, drawn_event_days
from tests._calendar_dates import every_date
from tests._modules_loaded_by_importing import package_modules_loaded_by_importing
from tests._unusable_numbers import NOT_FINITE_NUMBERS

_VALID_EVENT_WINDOW = EventWindow(months=(12,), weekdays=(0,), hours=(16,), events_per_year=1, event_hours=1.0)


# ---------------------------------------------------------------------------
# Step-1: EventWindow mask
# ---------------------------------------------------------------------------


class TestEventWindowMask:
    """Tests for EventWindow.mask() — selects winter-weekday-evening hours."""

    def test_event_window_mask_selects_winter_weekday_evening(self) -> None:
        """mask() returns True exactly for winter weekday 16/17/18:xx hours."""
        # Build a tz-aware DatetimeIndex with hand-verifiable points.
        # Dec 2024: Dec 2 = Monday, Dec 7 = Saturday.
        # Jul 2024: Jul 1 = Monday.
        idx = pd.DatetimeIndex(
            [
                # Monday Dec 2 — various hours
                "2024-12-02 15:00",
                "2024-12-02 16:00",
                "2024-12-02 17:00",
                "2024-12-02 18:00",
                "2024-12-02 19:00",
                # Saturday Dec 7 — in-window hour (but weekend)
                "2024-12-07 17:00",
                # Monday Jul 1 — in-window hour (but summer)
                "2024-07-01 17:00",
            ],
            tz="Europe/London",
        )

        ew = EventWindow(
            months=(11, 12, 1, 2),
            weekdays=(0, 1, 2, 3, 4),
            hours=(16, 17, 18),
            events_per_year=12,
            event_hours=3.0,
        )

        mask = ew.mask(idx)

        # Return type is a bool pd.Series indexed by the input
        assert isinstance(mask, pd.Series)
        assert mask.dtype == bool
        assert mask.index.equals(idx)

        # Mon Dec 15:00 — before window
        assert not bool(mask.iloc[0])
        # Mon Dec 16:00 — in window
        assert bool(mask.iloc[1])
        # Mon Dec 17:00 — in window
        assert bool(mask.iloc[2])
        # Mon Dec 18:00 — in window
        assert bool(mask.iloc[3])
        # Mon Dec 19:00 — hour excluded
        assert not bool(mask.iloc[4])
        # Sat Dec 17:00 — weekend excluded
        assert not bool(mask.iloc[5])
        # Mon Jul 17:00 — summer excluded
        assert not bool(mask.iloc[6])

        # Exactly 3 in-window rows: Mon Dec 16, 17, 18
        assert int(mask.sum()) == 3

    def test_event_window_mask_tz_naive(self) -> None:
        """mask() works on tz-naive DatetimeIndex as well as tz-aware."""
        # tz-naive index with same hand-verifiable points
        idx = pd.DatetimeIndex(
            [
                "2024-12-02 15:00",  # Mon Dec, before window
                "2024-12-02 17:00",  # Mon Dec, in window
                "2024-12-07 17:00",  # Sat Dec, weekend excluded
            ]
        )

        ew = EventWindow(
            months=(11, 12, 1, 2),
            weekdays=(0, 1, 2, 3, 4),
            hours=(16, 17, 18),
            events_per_year=12,
            event_hours=3.0,
        )
        mask = ew.mask(idx)

        assert isinstance(mask, pd.Series)
        assert mask.dtype == bool
        assert mask.index.equals(idx)
        assert mask.tolist() == [False, True, False]

    def test_mask_reads_its_index_without_a_warning(self) -> None:
        """mask() raises no warning, not even a pandas deprecation such as 3.1's of the index's weekday alias."""
        # Mon Dec 2 2024, 15:00 to 18:00: the first hour is before the window.
        idx = pd.date_range("2024-12-02 15:00", periods=4, freq="h", tz="Europe/London")
        window = EventWindow(
            months=(11, 12, 1, 2),
            weekdays=(0, 1, 2, 3, 4),
            hours=(16, 17, 18),
            events_per_year=12,
            event_hours=3.0,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mask = window.mask(idx)

        assert mask.tolist() == [False, True, True, True]


# ---------------------------------------------------------------------------
# Step-3: EventWindow validation
# ---------------------------------------------------------------------------


class TestEventWindowValidation:
    """EventWindow __post_init__ raises ConfigurationError for invalid fields."""

    def test_empty_months_raises(self) -> None:
        """Empty months tuple raises ConfigurationError."""
        with pytest.raises(ConfigurationError):
            EventWindow(months=(), weekdays=(0,), hours=(16,), events_per_year=1, event_hours=1.0)

    def test_empty_weekdays_raises(self) -> None:
        """Empty weekdays tuple raises ConfigurationError."""
        with pytest.raises(ConfigurationError):
            EventWindow(months=(12,), weekdays=(), hours=(16,), events_per_year=1, event_hours=1.0)

    def test_empty_hours_raises(self) -> None:
        """Empty hours tuple raises ConfigurationError."""
        with pytest.raises(ConfigurationError):
            EventWindow(months=(12,), weekdays=(0,), hours=(), events_per_year=1, event_hours=1.0)

    def test_lists_and_whole_numbers_are_held_as_the_tuples_and_numbers_read(self) -> None:
        window = EventWindow(
            months=[1, 2], weekdays=[0, 4], hours=[16.0, 17], events_per_year=12.0, event_hours=3
        )
        assert (window.months, window.weekdays, window.hours) == ((1, 2), (0, 4), (16, 17))
        for values in (window.months, window.weekdays, window.hours):
            assert type(values) is tuple
            assert [type(value) for value in values] == [int, int]
        assert window.events_per_year == 12
        assert type(window.events_per_year) is int
        assert window.event_hours == 3.0
        assert type(window.event_hours) is float

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            pytest.param("months", (0,), "months[0] must be between 1 and 12, got 0", id="month-0"),
            pytest.param("months", (13,), "months[0] must be between 1 and 12, got 13", id="month-13"),
            pytest.param(
                "months", (11, 0), "months[1] must be between 1 and 12, got 0", id="second-month-0"
            ),
            pytest.param("weekdays", (-1,), "weekdays[0] must be between 0 and 6, got -1", id="weekday--1"),
            pytest.param("weekdays", (7,), "weekdays[0] must be between 0 and 6, got 7", id="weekday-7"),
            pytest.param("hours", (-1,), "hours[0] must be between 0 and 23, got -1", id="hour--1"),
            pytest.param("hours", (24,), "hours[0] must be between 0 and 23, got 24", id="hour-24"),
            pytest.param("months", (1.5,), "months[0] must be a whole number, got 1.5", id="month-1.5"),
            pytest.param("months", "x", "months must be a list of whole numbers, got 'x'", id="months-word"),
            pytest.param("months", 12, "months must be a list of whole numbers, got 12", id="months-bare-12"),
            pytest.param(
                "events_per_year", 0, "events_per_year must be greater than 0, got 0", id="events-0"
            ),
            pytest.param(
                "events_per_year", -1, "events_per_year must be greater than 0, got -1", id="events--1"
            ),
            pytest.param(
                "events_per_year", 2.5, "events_per_year must be a whole number, got 2.5", id="events-2.5"
            ),
            pytest.param("event_hours", 0.0, "event_hours must be greater than 0, got 0.0", id="hours-0"),
            pytest.param("event_hours", -1.0, "event_hours must be greater than 0, got -1.0", id="hours--1"),
        ],
    )
    def test_a_value_its_field_cannot_hold_is_refused_naming_it(
        self, field: str, value: object, message: str
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            dataclasses.replace(_VALID_EVENT_WINDOW, **{field: value})
        assert str(exc_info.value) == message

    @pytest.mark.parametrize("field", ["months", "weekdays", "hours"])
    @pytest.mark.parametrize("value", NOT_FINITE_NUMBERS)
    def test_an_element_that_is_not_a_finite_number_is_refused_naming_its_position(
        self, field: str, value: object
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            dataclasses.replace(_VALID_EVENT_WINDOW, **{field: (value,)})
        assert str(exc_info.value) == f"{field}[0] must be a finite number, got {value!r}"

    @pytest.mark.parametrize("field", ["events_per_year", "event_hours"])
    @pytest.mark.parametrize("value", NOT_FINITE_NUMBERS)
    def test_a_number_that_is_not_a_finite_number_is_refused_naming_it(
        self, field: str, value: object
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            dataclasses.replace(_VALID_EVENT_WINDOW, **{field: value})
        assert str(exc_info.value) == f"{field} must be a finite number, got {value!r}"

    def test_valid_event_window_is_frozen(self) -> None:
        """Valid EventWindow is frozen — attribute assignment raises FrozenInstanceError."""
        ew = EventWindow(months=(12,), weekdays=(0,), hours=(16,), events_per_year=1, event_hours=1.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            ew.months = (11,)  # type: ignore[misc]

    def test_valid_event_window_is_picklable(self) -> None:
        """Valid EventWindow survives a pickle round-trip equal to the original."""
        ew = EventWindow(
            months=(11, 12, 1, 2),
            weekdays=(0, 1, 2, 3, 4),
            hours=(16, 17, 18),
            events_per_year=12,
            event_hours=3.0,
        )
        assert pickle.loads(pickle.dumps(ew)) == ew


# ---------------------------------------------------------------------------
# drawn_event_days: the seeded draw of an event window's days over a period
# ---------------------------------------------------------------------------


WINDOW = DEFAULT_EVENT_WINDOWS[0]
"""November to February weekdays, 12 events a year: 2024 has 87 such days and 2025 has 86."""

_EVERY_WEEKDAY = (0, 1, 2, 3, 4, 5, 6)


_YEAR_2024 = every_date(date(2024, 1, 1), date(2024, 12, 31))


def _every_day_window(months: tuple[int, ...], events_per_year: int) -> EventWindow:
    return EventWindow(
        months=months, weekdays=_EVERY_WEEKDAY, hours=(17,), events_per_year=events_per_year, event_hours=1.0
    )


@pytest.fixture
def global_generators_restored() -> Iterator[None]:
    """Put numpy's and the stdlib's global generators back as the test found them, so a test that seeds them leaves no later test on its worker a fixed stream."""
    numpy_state, stdlib_state = np.random.get_state(), random.getstate()
    yield
    np.random.set_state(numpy_state)
    random.setstate(stdlib_state)


class TestTheDaysDrawn:
    """A window draws its events' days from the period's eligible days, the same days for the same arguments."""

    def test_a_full_year_draws_the_window_s_events_per_year_on_distinct_eligible_days_in_order(self) -> None:
        days = drawn_event_days(WINDOW, _YEAR_2024, 0, position=0)

        assert len(days) == 12
        assert len(set(days)) == 12
        assert list(days) == sorted(days)
        assert all(type(day) is date for day in days)
        assert all(day.year == 2024 and day.month in (11, 12, 1, 2) and day.weekday() < 5 for day in days)

    def test_the_same_arguments_draw_the_same_days(self) -> None:
        assert drawn_event_days(WINDOW, _YEAR_2024, 0, position=0) == drawn_event_days(
            WINDOW, _YEAR_2024, 0, position=0
        )

    def test_another_seed_draws_other_days(self) -> None:
        assert drawn_event_days(WINDOW, _YEAR_2024, 1, position=0) != drawn_event_days(
            WINDOW, _YEAR_2024, 0, position=0
        )

    def test_another_position_draws_other_days(self) -> None:
        assert drawn_event_days(WINDOW, _YEAR_2024, 0, position=1) != drawn_event_days(
            WINDOW, _YEAR_2024, 0, position=0
        )

    def test_the_days_are_read_as_a_set_of_dates(self) -> None:
        in_order = drawn_event_days(WINDOW, _YEAR_2024, 0, position=0)

        assert drawn_event_days(WINDOW, list(reversed(_YEAR_2024)), 0, position=0) == in_order
        assert drawn_event_days(WINDOW, [*_YEAR_2024, date(2024, 1, 15)], 0, position=0) == in_order

    @pytest.mark.usefixtures("global_generators_restored")
    def test_the_draw_reads_and_advances_neither_global_generator(self) -> None:
        np.random.seed(11)
        random.seed(11)
        undisturbed = (np.random.random(), random.random())

        np.random.seed(11)
        random.seed(11)
        drawn_event_days(WINDOW, _YEAR_2024, 0, position=0)

        assert (np.random.random(), random.random()) == undisturbed


class TestHowManyDaysAreDrawn:
    """The count is the window's events per year times the share of each year's eligible days the period holds, rounded half up, from 1 to the eligible days."""

    def test_two_months_draw_their_share_of_the_year_s_events(self) -> None:
        days = drawn_event_days(WINDOW, every_date(date(2024, 1, 1), date(2024, 2, 29)), 0, position=0)

        assert len(days) == 6
        assert all(day.year == 2024 and day.month in (1, 2) and day.weekday() < 5 for day in days)

    def test_two_full_years_draw_each_year_s_events(self) -> None:
        days = drawn_event_days(WINDOW, every_date(date(2024, 1, 1), date(2025, 12, 31)), 0, position=0)

        assert len(days) == 24

    def test_each_year_s_days_count_over_that_year_s_own_eligible_days(self) -> None:
        february_2024_and_2025 = every_date(date(2024, 2, 1), date(2025, 2, 28))

        days = drawn_event_days(_every_day_window((2,), events_per_year=28), february_2024_and_2025, 0, position=0)

        # 28 × 29/29 + 28 × 28/28; over 2024's 29 eligible days alone, 28 × 57/29 would round to 55.
        assert len(days) == 56

    def test_a_period_across_new_year_counts_each_side_over_its_own_year(self) -> None:
        december_2023_and_january_2024 = every_date(date(2023, 12, 1), date(2024, 1, 31))
        winter_weekends = EventWindow(months=(12, 1), weekdays=(5, 6), hours=(17,), events_per_year=10, event_hours=1.0)

        days = drawn_event_days(winter_weekends, december_2023_and_january_2024, 0, position=0)

        # 10 × (10/19 + 8/17) = 9.97: 2023 has 19 such weekend days, 10 of them in December, and 2024 17, 8 in
        # January; over 2023's alone 10 × 18/19 would round to 9, and over 2024's alone 10 × 18/17 to 11.
        assert len(days) == 10
        assert all(
            (day.year, day.month) in ((2023, 12), (2024, 1)) and day.weekday() in (5, 6) for day in days
        )

    def test_a_half_event_rounds_up(self) -> None:
        window = _every_day_window((1, 2), events_per_year=5)

        days = drawn_event_days(window, every_date(date(2024, 1, 1), date(2024, 1, 30)), 0, position=0)

        assert len(days) == 3

    def test_a_period_holding_an_eligible_day_draws_at_least_one(self) -> None:
        assert drawn_event_days(WINDOW, [date(2024, 1, 15)], 0, position=0) == (date(2024, 1, 15),)

    def test_no_more_days_are_drawn_than_are_eligible(self) -> None:
        january = every_date(date(2024, 1, 1), date(2024, 1, 31))

        assert drawn_event_days(_every_day_window((1,), events_per_year=40), january, 0, position=0) == january

    def test_a_period_with_no_eligible_day_draws_none(self) -> None:
        assert drawn_event_days(WINDOW, every_date(date(2024, 6, 1), date(2024, 6, 30)), 0, position=0) == ()


class TestRefusals:
    """Each argument it cannot read is refused naming it."""

    def test_a_moment_among_the_days_is_refused_naming_its_position(self) -> None:
        moment = datetime(2024, 1, 16)

        with pytest.raises(ConfigurationError) as exc_info:
            drawn_event_days(WINDOW, [date(2024, 1, 15), moment], 0, position=0)

        assert str(exc_info.value) == f"days[1] must be a date, got {moment!r}"

    @pytest.mark.parametrize(
        ("seed", "requirement"),
        [pytest.param(-1, "at least 0", id="negative"), pytest.param(True, "a finite number", id="boolean")],
    )
    def test_a_seed_that_is_not_a_whole_number_of_at_least_0_is_refused_naming_it(
        self, seed: object, requirement: str
    ) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            drawn_event_days(WINDOW, _YEAR_2024, seed, position=0)  # type: ignore[arg-type]

        assert str(exc_info.value) == f"seed must be {requirement}, got {seed!r}"

    def test_a_negative_position_is_refused_naming_it(self) -> None:
        with pytest.raises(ConfigurationError) as exc_info:
            drawn_event_days(WINDOW, _YEAR_2024, 0, position=-1)

        assert str(exc_info.value) == "position must be at least 0, got -1"


# ---------------------------------------------------------------------------
# Layering: the schedule sits below the pricing
# ---------------------------------------------------------------------------


def test_importing_the_event_schedule_does_not_load_the_grid_services_pricing_above_it() -> None:
    """event_schedule never imports gridservices, so a fresh interpreter that imports the schedule has not loaded the pricing."""
    loaded = package_modules_loaded_by_importing("solar_challenge.event_schedule")

    assert "solar_challenge.gridservices" not in loaded, (
        f"importing solar_challenge.event_schedule loaded solar_challenge.gridservices, which sits above it: {sorted(loaded)}"
    )
