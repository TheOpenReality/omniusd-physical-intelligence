"""Score a new X5 microwave episode from measured physics ticks. See grader.md."""
import argparse
import json
import math
from pathlib import Path


RADIUS_M = 0.030
WINDOW_S = 0.250
FLAGS = ('grasped', 'on_plate', 'timer_set', 'start_pressed')
ORDER = ('opened', 'grasped', 'lifted', 'placed', 'closed', 'timer_set', 'started')


def grade(rows, *, start_mode, height_min_m, height_max_m, max_speed_m_s,
          min_lift_m=0.02, open_fraction=0.8, closed_fraction=0.05, step_s=1/120):
    """Return a JSON-compatible verdict. Invalid measurements raise ValueError."""
    thresholds = dict(height_min_m=height_min_m, height_max_m=height_max_m,
                      max_speed_m_s=max_speed_m_s, min_lift_m=min_lift_m,
                      open_fraction=open_fraction, closed_fraction=closed_fraction,
                      radius_m=RADIUS_M, window_s=WINDOW_S, step_s=step_s)
    if (start_mode not in ('timer', 'button') or not all(map(math.isfinite, thresholds.values()))
            or not 0 <= closed_fraction < open_fraction <= 1 or not 0 < step_s < WINDOW_S
            or height_min_m > height_max_m or min_lift_m <= 0 or max_speed_m_s < 0):
        raise ValueError('Invalid microwave grading configuration')

    rows = list(rows)
    events, windows, failures = {}, {}, []
    span = math.ceil(WINDOW_S / step_s - 1e-9)
    # A missing tick, duplicated timestamp or clock reset invalidates the evidence.
    for i, row in enumerate(rows):
        food, center = row['food_xyz_m'], row['center_xyz_m']
        measurements = (row['t'], row['speed_m_s'], row['door_fraction'], *food, *center)
        if (len(food) != 3 or len(center) != 3 or row['speed_m_s'] < 0
                or not 0 <= row['door_fraction'] <= 1
                or not all(type(x) in (int, float) and math.isfinite(x) for x in measurements)
                or any(type(row[k]) is not bool for k in FLAGS)
                or type(row.get('housing_contact', False)) is not bool):
            raise ValueError(f'Invalid measurement at sample {i}')
        if abs(row['t'] - rows[0]['t'] - i * step_s) > step_s * 0.01:
            raise ValueError(f'Discontinuous physics time at sample {i}')
    if not rows:
        raise ValueError('No physics ticks')
    if rows[0]['door_fraction'] > closed_fraction or any(rows[0][k] for k in FLAGS):
        failures.append('invalid_initial_state')

    # Retain the furthest valid progress if all grasp attempts fail.
    attempt = {}
    for i in range(1, len(rows)):
        prev, row = rows[i - 1], rows[i]
        closed = row['door_fraction'] <= closed_fraction
        if 'lifted' not in events:
            if closed:
                attempt.clear()
            if row['door_fraction'] >= open_fraction:
                attempt.setdefault('opened', i)
            if 'opened' not in attempt:
                continue
            if not row['grasped']:
                attempt.pop('grasped', None)
            elif i > attempt['opened'] and not prev['grasped']:
                attempt['grasped'] = i
            elif 'grasped' in attempt:
                z0 = max(rows[0]['food_xyz_m'][2], rows[attempt['grasped']]['food_xyz_m'][2])
                if row['food_xyz_m'][2] - z0 >= min_lift_m - 1e-12 and not row['on_plate']:
                    attempt['lifted'] = i
            if len(attempt) > len(events):
                events = attempt.copy()
        elif 'placed' not in events:
            if closed:
                failures.append('door_closed_before_placement')
                break
            if row['on_plate'] and not row['grasped']:
                events['placed'] = i
        elif 'closed' not in events:
            if closed:
                events['closed'] = i
        elif not closed:
            failures.append('door_reopened')
            break
        elif 'timer_set' not in events:
            if row['timer_set'] and not prev['timer_set']:
                events['timer_set'] = i
                if start_mode == 'timer':
                    events['started'] = i
        elif (start_mode == 'button' and row['timer_set'] and row['start_pressed']
              and not prev['start_pressed']):
            events.setdefault('started', i)

    def check_window(name, first, last):
        if first < 0 or last >= len(rows):
            failures.append(name + '_too_short')
            return
        subset = rows[first:last + 1]
        radius = [math.dist(r['food_xyz_m'][:2], r['center_xyz_m'][:2]) for r in subset]
        height = [r['food_xyz_m'][2] - r['center_xyz_m'][2] for r in subset]
        speed = max(r['speed_m_s'] for r in subset)
        free = all(not r['grasped'] and r['on_plate'] for r in subset)
        windows[name] = dict(begin_s=subset[0]['t'], end_s=subset[-1]['t'], samples=len(subset),
                             max_offset_mm=1000 * max(radius), min_height_m=min(height),
                             max_height_m=max(height), max_speed_m_s=speed, released_on_plate=free)
        if not free:
            failures.append(name + '_support')
        if max(radius) > RADIUS_M + 1e-12:
            failures.append(name + '_radius')
        if min(height) < height_min_m - 1e-12 or max(height) > height_max_m + 1e-12:
            failures.append(name + '_height')
        if speed > max_speed_m_s:
            failures.append(name + '_speed')

    if 'placed' in events:
        check_window('placement', events['placed'], events['placed'] + span)
        if 'closed' in events and events['closed'] <= events['placed'] + span:
            failures.append('closed_during_placement_window')
    if 'started' in events:
        if len(rows) - 1 - span < events['started']:
            failures.append('insufficient_time_after_start')
        check_window('final', len(rows) - 1 - span, len(rows) - 1)
    else:
        failures.append('missing_' + next(k for k in ORDER if k not in events))

    contact_ticks = sum(r.get('housing_contact', False) for r in rows)
    return dict(protocol='x5-microwave-rebuild-v1', start_mode=start_mode, thresholds=thresholds,
                success=not failures, failures=failures, samples=len(rows),
                events_s={name: rows[i]['t'] for name, i in events.items()}, windows=windows,
                housing_contact_ticks=contact_ticks if all('housing_contact' in r for r in rows) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path, help='One JSON object per physics tick')
    parser.add_argument('--start-mode', choices=('button', 'timer'), required=True)
    parser.add_argument('--height-min-m', type=float, required=True)
    parser.add_argument('--height-max-m', type=float, required=True)
    parser.add_argument('--max-speed-m-s', type=float, required=True)
    parser.add_argument('--min-lift-m', type=float, default=0.02)
    parser.add_argument('--open-fraction', type=float, default=0.8)
    parser.add_argument('--closed-fraction', type=float, default=0.05)
    parser.add_argument('--step-s', type=float, default=1/120)
    args = vars(parser.parse_args())
    with args.pop('trace').open() as stream:
        print(json.dumps(grade(map(json.loads, stream), **args), allow_nan=False))


if __name__ == '__main__':
    main()
