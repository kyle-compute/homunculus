"""Build a file:// replay alongside a g1_track.py recording."""
import json
import math
import sys
from pathlib import Path
from datetime import datetime, timezone

root = Path(sys.argv[1]).resolve()
status = json.loads((root / 'status.json').read_text())


def records(name):
    with (root / (name + '.jsonl')).open() as stream:
        for line in stream:
            if line.endswith('\n'):
                yield json.loads(line)


def elapsed(ns):
    return round((int(ns) - origin) / 1e9, 6)


rows, gaps, signals = [], [], []
previous = None
anchor = None
for tick in records('ticks'):
    samples = tick['samples']
    base = samples['base']
    if not rows:
        origin = int(tick['host_time_ns'])
        epoch = base['clock_epoch']
        for group, sample in samples.items():
            if group != 'base':
                for field in ('positions', 'velocities'):
                    for key in sample['values'][field]:
                        signals.append((group, field, key))
    if tick['context_id'] != status['context_id'] or base['clock_epoch'] != epoch:
        raise ValueError('Coordinate system changed')
    t = elapsed(tick['host_time_ns'])
    if rows and (tick['sequence'] != previous + 1 or t - rows[-1][0] > .2):
        gaps.append([rows[-1][0], t])
    previous = tick['sequence']
    pose = [None] * 5
    if base['valid']:
        p, v = (base['values'][k] for k in ('positions', 'velocities'))
        x, y, a = p['x_m'], p['y_m'], p['yaw_rad']
        if anchor is None:
            anchor = x, y, a
        x0, y0, a0 = anchor
        c, s = math.cos(a0), math.sin(a0)
        pose = [(x-x0)*c+(y-y0)*s, (y-y0)*c-(x-x0)*s,
                math.degrees(math.remainder(a-a0, math.tau)),
                v['linear_speed_m_s'], v['yaw_rate_rad_s']]
    values = pose + [samples[g]['values'][f][k] if samples[g]['valid'] else None
                     for g, f, k in signals]
    rows.append([t] + [round(n, 6) if n is not None else None for n in values])

frames, actions, log = [], [], []
missing = 0


def camera(obs, folder):
    global missing
    for im in obs.get('images', []):
        if im['kind'] != 'rgb' or im['sensor'] != 'head':
            continue
        path = folder / ('head-rgb-' + im['handle'] + '.jpg')
        if im['clock_epoch'] == epoch and path.is_file():
            frames.append([elapsed(im['capture_time_ns']), path.relative_to(root).as_posix()])
        else:
            missing += 1


clock = []
for record in records('camera'):
    if 'observation' in record:
        clock.append((record['wall_ns'], elapsed(record['observation']['issued_time_ns'])))
        camera(record['observation'], root / 'frames')
    else:
        missing += 1

def wall_time(ns):
    if not clock:
        return round((ns - status['start_ns']) / 1e9, 4)
    wall, t = min(clock, key=lambda pair: abs(ns-pair[0]))
    return round(t+(ns-wall)/1e9, 4)


requests = {}
outcomes = {}
if (root / 'outcomes.jsonl').exists():
    for record in records('outcomes'):
        if 'goal' in record:
            goal = record['goal']
            outcomes[goal['goal_id']] = goal

for step in records('steps'):
    if 'note' in step:
        entry = dict(note=step['note'], time=wall_time(step['wall_ns']),
                     utc=datetime.fromtimestamp(step['wall_ns']/1e9, timezone.utc).isoformat(),
                     argv=step.get('argv', [])[4:])
        log.append(entry)
        if 'id' in step:
            requests[step['id']] = entry
        continue
    entry = requests[step['id']]
    entry.update(duration=(step['wall_ns']-step['id'])/1e9, code=step.get('exit'),
                 error=step.get('error') or step.get('stderr'))
    if 'stdout' not in step:
        continue
    try:
        reply = json.loads(step['stdout'])
    except ValueError:
        reply = step['stdout']
    entry['reply'] = reply
    if not isinstance(reply, dict):
        continue
    if reply.get('images'):
        entry['time'] = elapsed(reply['images'][0]['capture_time_ns'])
    elif reply.get('issued_time_ns'):
        entry['time'] = elapsed(reply['issued_time_ns'])
    camera(reply, root / 'views' / str(step['id']))
    if reply.get('goal_id') and reply.get('finished_time_ns') and reply.get('result'):
        outcomes[reply['goal_id']] = reply

# A submit, inspection and cancellation can all refer to one motion. Keep
# request order in the transcript and actual activation order in the player.
seen = set()
for entry in log:
    reply = entry.get('reply')
    if not isinstance(reply, dict) or not reply.get('goal_id'):
        continue
    goal_id = reply['goal_id']
    if goal_id in seen:
        continue
    seen.add(goal_id)
    goal = outcomes.get(goal_id)
    if not goal:
        entry['pending'] = True
        continue
    entry['outcome'] = goal
    if goal['state'] != 'succeeded':
        entry['goalFailed'] = True
    if goal.get('activated_time_ns') and goal.get('finished_time_ns'):
        start = elapsed(goal['activated_time_ns'])
        if '--async' not in entry['argv']:
            entry['time'] = start
        actions.append([start, elapsed(goal['finished_time_ns']), goal['contract']['action'],
                        goal['result'], goal_id])
actions.sort(key=lambda a: a[0])
indices = {a[4]: i for i, a in enumerate(actions)}
for entry in log:
    goal_id = entry.get('outcome', {}).get('goal_id')
    if goal_id in indices:
        entry['action'] = indices[goal_id]

frames.sort()
end = datetime.fromtimestamp(status['last_tick_ns']/1e9, timezone.utc)
data = dict(log=log, events=list(records('events')), rows=rows, frames=frames, actions=actions, signals=signals, gaps=gaps,
            invalid=status['invalid'], missing=missing, end=end.strftime('%d %b %Y · %H:%M:%S UTC'))
template = Path(__file__).with_name('trace.html').read_text()
out = root / 'replay.html'
out.write_text(template.replace('/*DATA*/', json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')))
print(out, len(rows), len(frames), len(actions), len(signals), gaps, missing)
for _, _, a, *_ in actions:
    print(str(a)[:230])
