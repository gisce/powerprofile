from datetime import datetime, timedelta

from expects import equal, expect
from mamba import description, it

from powerprofile.powerprofile import PowerProfile, PowerProfileQh, TIMEZONE


def profile_with_hole(profile_class, start, end, hole=None):
    profile = profile_class()
    step = timedelta(seconds=profile.SAMPLING_INTERVAL)
    rows = []
    stamp = start
    while stamp <= end:
        if stamp != hole:
            rows.append({'timestamp': stamp, 'value': 1})
        stamp = TIMEZONE.normalize(stamp + step)
    profile.load(rows, start=start, end=end)
    return profile


def assert_autumn_holes(profile_class, minute):
    start = TIMEZONE.localize(datetime(2026, 10, 25, 1))
    end = TIMEZONE.localize(datetime(2026, 10, 25, 5))
    after_change = TIMEZONE.localize(datetime(2026, 10, 25, 4, minute))
    repeated_hour = TIMEZONE.localize(datetime(2026, 10, 25, 2, minute), is_dst=False)
    for hole in (after_change, repeated_hour):
        profile = profile_with_hole(profile_class, start, end, hole)
        expect(profile.get_all_holes()).to(equal((False, [hole])))


def assert_spring_holes(profile_class, minute):
    start = TIMEZONE.localize(datetime(2026, 3, 29, 1))
    end = TIMEZONE.localize(datetime(2026, 3, 29, 5))
    hole = TIMEZONE.localize(datetime(2026, 3, 29, 4, minute))
    complete = profile_with_hole(profile_class, start, end)
    expect(complete.get_all_holes()).to(equal((True, None)))
    incomplete = profile_with_hole(profile_class, start, end, hole)
    expect(incomplete.get_all_holes()).to(equal((False, [hole])))


with description('Holes across daylight saving transitions'):
    with it('keeps the two occurrences of the autumn hour distinct (H)'):
        assert_autumn_holes(PowerProfile, 0)

    with it('keeps the two occurrences of the autumn quarter-hours distinct (QH)'):
        assert_autumn_holes(PowerProfileQh, 45)

    with it('does not count the skipped spring hour as missing (H)'):
        assert_spring_holes(PowerProfile, 0)

    with it('does not count the skipped spring quarter-hours as missing (QH)'):
        assert_spring_holes(PowerProfileQh, 45)
