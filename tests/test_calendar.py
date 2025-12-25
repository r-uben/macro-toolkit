"""Tests for calendar utilities (FOMC calendar and regime filtering)."""

import numpy as np
import pandas as pd
import pytest

from macro_toolkit.data.calendar import (
    FOMCCalendar,
    RegimeFilter,
    FOMC_MEETING_DATES,
    REGIME_PERIODS,
)


@pytest.fixture
def sample_dataframe():
    """Create sample DataFrame for filtering tests."""
    dates = pd.date_range("2007-01-01", "2023-12-31", freq="ME")
    np.random.seed(42)
    return pd.DataFrame({
        "value": np.random.randn(len(dates)),
        "value2": np.random.randn(len(dates)),
    }, index=dates)


class TestFOMCCalendar:
    """Tests for FOMCCalendar class."""

    def test_init_default(self):
        """Test default initialization."""
        cal = FOMCCalendar()

        assert len(cal.meetings) > 0
        assert isinstance(cal.meetings, pd.DatetimeIndex)

    def test_init_custom_dates(self):
        """Test initialization with custom dates."""
        custom_dates = ["2020-01-01", "2020-06-15", "2020-12-01"]
        cal = FOMCCalendar(meeting_dates=custom_dates)

        assert len(cal.meetings) == 3
        assert pd.Timestamp("2020-01-01") in cal.meetings

    def test_is_meeting_date_true(self):
        """Test is_meeting_date returns True for FOMC date."""
        cal = FOMCCalendar()

        # Test a known FOMC meeting date
        assert cal.is_meeting_date("2020-01-29")

    def test_is_meeting_date_false(self):
        """Test is_meeting_date returns False for non-FOMC date."""
        cal = FOMCCalendar()

        # Arbitrary date that's not an FOMC meeting
        assert not cal.is_meeting_date("2020-01-15")

    def test_is_meeting_month_true(self):
        """Test is_meeting_month returns True for FOMC month."""
        cal = FOMCCalendar()

        # January 2020 had an FOMC meeting
        assert cal.is_meeting_month("2020-01-15")

    def test_is_meeting_month_false(self):
        """Test is_meeting_month returns False for non-FOMC month."""
        cal = FOMCCalendar()

        # April 2020 had no FOMC meeting (only March and June)
        # Actually, April 2020 did have a meeting (April 29)
        # Let's pick a month without one
        # Most months have meetings, so we need to check the data
        # For this test, we'll use a custom calendar
        custom_cal = FOMCCalendar(meeting_dates=["2020-01-15", "2020-03-15"])
        assert not custom_cal.is_meeting_month("2020-02-15")

    def test_get_meetings_in_range(self):
        """Test getting meetings in date range."""
        cal = FOMCCalendar()

        meetings = cal.get_meetings_in_range("2020-01-01", "2020-12-31")

        assert isinstance(meetings, pd.DatetimeIndex)
        assert len(meetings) > 0
        assert all(meetings >= "2020-01-01")
        assert all(meetings <= "2020-12-31")

    def test_get_meetings_in_range_empty(self):
        """Test getting meetings in range with no meetings."""
        cal = FOMCCalendar(meeting_dates=["2020-06-15"])

        meetings = cal.get_meetings_in_range("2020-01-01", "2020-05-31")

        assert len(meetings) == 0

    def test_get_meeting_months(self):
        """Test getting meeting months in range."""
        cal = FOMCCalendar()

        months = cal.get_meeting_months("2020-01-01", "2020-12-31")

        assert isinstance(months, pd.PeriodIndex)
        assert len(months) > 0

    def test_filter_to_meeting_months(self, sample_dataframe):
        """Test filtering DataFrame to meeting months."""
        cal = FOMCCalendar()

        filtered = cal.filter_to_meeting_months(sample_dataframe)

        assert isinstance(filtered, pd.DataFrame)
        assert len(filtered) <= len(sample_dataframe)

        # All remaining months should be meeting months
        for date in filtered.index:
            assert cal.is_meeting_month(date)

    def test_add_meeting_indicator(self, sample_dataframe):
        """Test adding meeting month indicator column."""
        cal = FOMCCalendar()

        result = cal.add_meeting_indicator(sample_dataframe)

        assert "is_meeting_month" in result.columns
        assert result["is_meeting_month"].dtype == bool
        assert result["is_meeting_month"].any()  # At least some True

    def test_add_meeting_indicator_custom_name(self, sample_dataframe):
        """Test adding indicator with custom column name."""
        cal = FOMCCalendar()

        result = cal.add_meeting_indicator(sample_dataframe, col_name="fomc_month")

        assert "fomc_month" in result.columns
        assert "is_meeting_month" not in result.columns


class TestFOMCMeetingDates:
    """Tests for FOMC_MEETING_DATES constant."""

    def test_meeting_dates_format(self):
        """Test that all dates are valid."""
        for date_str in FOMC_MEETING_DATES:
            # Should parse without error
            date = pd.Timestamp(date_str)
            assert date.year >= 1990
            assert date.year <= 2030

    def test_meeting_dates_order(self):
        """Test that dates are in chronological order."""
        dates = [pd.Timestamp(d) for d in FOMC_MEETING_DATES]

        for i in range(1, len(dates)):
            assert dates[i] > dates[i - 1]

    def test_multiple_meetings_per_year(self):
        """Test that each year has multiple meetings."""
        dates = pd.to_datetime(FOMC_MEETING_DATES)

        for year in range(2000, 2024):
            year_meetings = dates[dates.year == year]
            assert len(year_meetings) >= 6, f"Year {year} has only {len(year_meetings)} meetings"


class TestRegimeFilter:
    """Tests for RegimeFilter class."""

    def test_init_default(self):
        """Test default initialization."""
        rf = RegimeFilter()

        assert len(rf.regimes) > 0
        assert "zlb_1" in rf.regimes
        assert "covid" in rf.regimes

    def test_init_custom_regimes(self):
        """Test initialization with custom regimes."""
        custom = {"custom_period": ("2015-01-01", "2015-12-31")}
        rf = RegimeFilter(custom_regimes=custom)

        assert "custom_period" in rf.regimes
        assert "zlb_1" in rf.regimes  # Default regimes still present

    def test_exclude_single_regime(self, sample_dataframe):
        """Test excluding a single regime."""
        rf = RegimeFilter()

        result = rf.exclude(sample_dataframe, "covid")

        assert len(result) < len(sample_dataframe)

        # No dates in COVID period should remain
        covid_start, covid_end = REGIME_PERIODS["covid"]
        covid_mask = (result.index >= covid_start) & (result.index <= covid_end)
        assert not covid_mask.any()

    def test_exclude_multiple_regimes(self, sample_dataframe):
        """Test excluding multiple regimes."""
        rf = RegimeFilter()

        result = rf.exclude(sample_dataframe, ["zlb_1", "covid"])

        # Both periods should be excluded
        for regime in ["zlb_1", "covid"]:
            start, end = REGIME_PERIODS[regime]
            mask = (result.index >= start) & (result.index <= end)
            assert not mask.any()

    def test_exclude_zlb_shortcut(self, sample_dataframe):
        """Test 'zlb' shortcut excludes both ZLB periods."""
        rf = RegimeFilter()

        result = rf.exclude(sample_dataframe, "zlb")

        # Both ZLB periods should be excluded
        for regime in ["zlb_1", "zlb_2"]:
            start, end = REGIME_PERIODS[regime]
            mask = (result.index >= start) & (result.index <= end)
            assert not mask.any()

    def test_exclude_invalid_regime_raises(self, sample_dataframe):
        """Test that invalid regime name raises error."""
        rf = RegimeFilter()

        with pytest.raises(ValueError, match="Unknown regime"):
            rf.exclude(sample_dataframe, "invalid_regime")

    def test_include_only_single_regime(self, sample_dataframe):
        """Test including only a single regime."""
        rf = RegimeFilter()

        result = rf.include_only(sample_dataframe, "gfc")

        # All dates should be in GFC period
        gfc_start, gfc_end = REGIME_PERIODS["gfc"]
        assert all(result.index >= gfc_start)
        assert all(result.index <= gfc_end)

    def test_include_only_multiple_regimes(self, sample_dataframe):
        """Test including multiple regimes."""
        rf = RegimeFilter()

        result = rf.include_only(sample_dataframe, ["gfc", "covid"])

        # All dates should be in one of the periods
        gfc_start, gfc_end = pd.Timestamp(REGIME_PERIODS["gfc"][0]), pd.Timestamp(REGIME_PERIODS["gfc"][1])
        covid_start, covid_end = pd.Timestamp(REGIME_PERIODS["covid"][0]), pd.Timestamp(REGIME_PERIODS["covid"][1])

        for date in result.index:
            in_gfc = gfc_start <= date <= gfc_end
            in_covid = covid_start <= date <= covid_end
            assert in_gfc or in_covid

    def test_include_only_invalid_regime_raises(self, sample_dataframe):
        """Test that invalid regime name raises error."""
        rf = RegimeFilter()

        with pytest.raises(ValueError, match="Unknown regime"):
            rf.include_only(sample_dataframe, "invalid_regime")

    def test_add_regime_indicator(self, sample_dataframe):
        """Test adding regime indicator column."""
        rf = RegimeFilter()

        result = rf.add_regime_indicator(sample_dataframe, "covid")

        assert "covid" in result.columns
        assert result["covid"].dtype == bool

        # Check that COVID period is marked True
        covid_start, covid_end = REGIME_PERIODS["covid"]
        covid_rows = result[(result.index >= covid_start) & (result.index <= covid_end)]
        assert covid_rows["covid"].all()

    def test_add_regime_indicator_custom_name(self, sample_dataframe):
        """Test adding indicator with custom column name."""
        rf = RegimeFilter()

        result = rf.add_regime_indicator(sample_dataframe, "covid", col_name="pandemic")

        assert "pandemic" in result.columns
        assert "covid" not in result.columns

    def test_add_regime_indicator_invalid_raises(self, sample_dataframe):
        """Test that invalid regime raises error."""
        rf = RegimeFilter()

        with pytest.raises(ValueError, match="Unknown regime"):
            rf.add_regime_indicator(sample_dataframe, "invalid")

    def test_list_regimes(self):
        """Test listing available regimes."""
        rf = RegimeFilter()

        regimes = rf.list_regimes()

        assert isinstance(regimes, dict)
        assert "zlb_1" in regimes
        assert isinstance(regimes["zlb_1"], tuple)
        assert len(regimes["zlb_1"]) == 2

    def test_add_custom_regime(self):
        """Test adding custom regime after initialization."""
        rf = RegimeFilter()

        rf.add_custom_regime("test_period", "2022-01-01", "2022-06-30")

        assert "test_period" in rf.regimes
        assert rf.regimes["test_period"] == ("2022-01-01", "2022-06-30")


class TestRegimePeriods:
    """Tests for REGIME_PERIODS constant."""

    def test_regime_periods_structure(self):
        """Test that regime periods have correct structure."""
        for name, (start, end) in REGIME_PERIODS.items():
            assert isinstance(name, str)
            # Should parse as dates
            start_date = pd.Timestamp(start)
            end_date = pd.Timestamp(end)
            assert end_date >= start_date

    def test_key_regimes_present(self):
        """Test that key regimes are present."""
        key_regimes = ["zlb_1", "zlb_2", "covid", "gfc"]
        for name in key_regimes:
            assert name in REGIME_PERIODS

    def test_zlb_periods_non_overlapping(self):
        """Test that ZLB periods don't overlap."""
        zlb1_start, zlb1_end = REGIME_PERIODS["zlb_1"]
        zlb2_start, zlb2_end = REGIME_PERIODS["zlb_2"]

        zlb1_end_dt = pd.Timestamp(zlb1_end)
        zlb2_start_dt = pd.Timestamp(zlb2_start)

        assert zlb1_end_dt < zlb2_start_dt


class TestCalendarIntegration:
    """Integration tests combining FOMC calendar and regime filtering."""

    def test_exclude_regime_keep_meeting_months(self, sample_dataframe):
        """Test excluding regime while keeping FOMC meeting months."""
        rf = RegimeFilter()
        cal = FOMCCalendar()

        # First exclude COVID
        no_covid = rf.exclude(sample_dataframe, "covid")

        # Then filter to meeting months
        result = cal.filter_to_meeting_months(no_covid)

        # Should have data, all in meeting months, none in COVID
        assert len(result) > 0

        covid_start = pd.Timestamp(REGIME_PERIODS["covid"][0])
        covid_end = pd.Timestamp(REGIME_PERIODS["covid"][1])
        for date in result.index:
            assert cal.is_meeting_month(date)
            assert not (covid_start <= date <= covid_end)

    def test_add_both_indicators(self, sample_dataframe):
        """Test adding both meeting and regime indicators."""
        rf = RegimeFilter()
        cal = FOMCCalendar()

        result = cal.add_meeting_indicator(sample_dataframe)
        result = rf.add_regime_indicator(result, "covid")

        assert "is_meeting_month" in result.columns
        assert "covid" in result.columns

        # Can filter on both
        meeting_no_covid = result[result["is_meeting_month"] & ~result["covid"]]
        assert len(meeting_no_covid) > 0
