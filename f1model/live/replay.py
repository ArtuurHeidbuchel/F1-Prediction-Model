"""Turn an event source into one snapshot per lap, and print it."""
from typing import Iterator

from .adapter import RecordedRace
from .events import GREEN, EventSource, TrackStatus
from .state import RaceState, Snapshot


def snapshots(source: EventSource, state: RaceState | None = None, grid: bool = False) -> Iterator[Snapshot]:
    """Yields each time the leader completes a lap and, with `grid`, also at the start (lap 0).
    Pass in `state` to keep it: after the last snapshot it also contains the cars that finished
    behind the winner."""
    state = state or RaceState(source.info)
    started = None
    for event in source:
        if grid and started and event.t > started:  # everything known at lights out is in
            yield state.snapshot()
            grid = False
        if started is None and isinstance(event, TrackStatus) and event.status == GREEN:
            started = event.t
        lap = state.leader_lap
        state.apply(event)
        if state.leader_lap > lap:
            yield state.snapshot()


def _gap_text(car, first: bool) -> str:
    if car.stopped:
        return "stopped"
    if first:
        return "leader"
    if car.laps_down:
        return f"+{car.laps_down} lap" + "s" * (car.laps_down > 1)
    return "" if car.gap_to_leader is None else f"+{car.gap_to_leader:.1f}"


def format_snapshot(snap: Snapshot) -> str:
    head = f"Lap {snap.lap} ({snap.laps_left} left)  {snap.t:%H:%M:%S} UTC  {snap.track_status}"
    lines = [head + ("  rain" if snap.raining else "")]
    for i, c in enumerate(snap.cars):
        tyre = f"{(c.compound or '?')[:6]:<6} {c.tyre_age:>2}"
        last = f"{c.last_lap:7.3f}" if c.last_lap else "      -"
        lines.append(f"  {i + 1:>2} {c.code:<4}{_gap_text(c, i == 0):>9}  {last}  {tyre}  "
                     f"{c.stops} stop{'' if c.stops == 1 else 's'}{'  PIT' if c.in_pit else ''}")
    return "\n".join(lines)


def print_replay(session_key: int, lap: int | None = None) -> None:
    race = RecordedRace.load(session_key)
    print(f"{race.info.circuit} {race.info.year}, {race.info.scheduled_laps} laps scheduled")
    for snap in snapshots(race):
        if lap is None:
            order = " ".join(c.code for c in snap.cars if not c.stopped)
            print(f"{snap.lap:>3} {snap.track_status:<5} {order}")
        elif snap.lap == lap:
            print(format_snapshot(snap))
            return
    if lap is not None:
        raise SystemExit(f"The race has no lap {lap}")
