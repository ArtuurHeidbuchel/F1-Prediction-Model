"""The race as known at one moment, built only from the events seen so far."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from statistics import median

from .events import (FINISHED, GREEN, PRE_RACE, RED, SAFETY_CAR, VSC, Event, GapUpdated, LapCompleted,
                     PitEntered, PitExited, PositionChanged, RaceInfo, TrackStatus, TyresFitted, Weather)

STOPPED_AFTER = 1.5  # typical laps without crossing the line before a car counts as stopped
RACING = (GREEN, SAFETY_CAR, VSC)
FLAG_DELAY = timedelta(seconds=20)  # the flag message can arrive just after the winner crosses


@dataclass
class _Car:
    position: int | None = None
    gap_to_leader: float | None = None
    gap_to_ahead: float | None = None
    laps_down: int = 0
    laps_done: int = 0
    lap_times: list = field(default_factory=list)  # one per completed lap, None if unknown
    crossed_at: float = 0.0  # race clock at the last line crossing
    in_pit: bool = False
    stops: int = 0  # red-flag stoppages excluded
    compound: str | None = None
    tyre_age_fitted: int = 0
    tyre_first_lap: int = 1
    finished: bool = False


@dataclass(frozen=True)
class CarSnapshot:
    driver: int
    code: str
    position: int | None
    gap_to_leader: float | None
    gap_to_ahead: float | None
    laps_down: int
    laps_done: int
    last_lap: float | None
    recent_laps: tuple  # up to the last 5 lap times, oldest first
    compound: str | None
    tyre_age: int
    stops: int
    in_pit: bool
    stopped: bool


@dataclass(frozen=True)
class Snapshot:
    t: datetime
    lap: int  # laps completed by the leader
    laps_left: int  # of the scheduled distance
    track_status: str
    raining: bool
    track_temp: float | None
    air_temp: float | None
    cars: tuple  # CarSnapshots in running order, stopped cars last


class RaceState:
    def __init__(self, info: RaceInfo):
        self.info = info
        self.t: datetime | None = None
        self.track_status = PRE_RACE
        self.weather: Weather | None = None
        self.leader_lap = 0
        self._leader_crossed: datetime | None = None
        self._leader_crossed_at = 0.0  # the same moment on the race clock
        self._leader_lap_time = 0.0  # racing seconds the leader needed for the latest lap
        self._clock = 0.0  # seconds of racing so far: stands still under red flags
        self._cars = {n: _Car() for n in info.drivers}

    def apply(self, e: Event) -> None:
        if self.t and e.t < self.t:
            raise ValueError(f"Event out of order: {e} after {self.t}")
        if self.t and self.track_status in RACING:
            self._clock += (e.t - self.t).total_seconds()
        self.t = e.t

        match e:
            case TrackStatus():
                self._set_status(e.status)
            case Weather():
                self.weather = e
            case _ if e.driver not in self._cars:
                pass  # not in the entry list
            case PositionChanged():
                self._cars[e.driver].position = e.position
            case GapUpdated():
                car = self._cars[e.driver]
                if e.to_leader is not None or e.laps_down:  # the feed sometimes skips a value
                    car.gap_to_leader, car.laps_down = e.to_leader, e.laps_down
                if e.to_ahead is not None:
                    car.gap_to_ahead = e.to_ahead
            case PitEntered():
                self._cars[e.driver].in_pit = True
            case PitExited():
                car = self._cars[e.driver]
                car.in_pit = False
                car.stops += not e.stoppage
            case TyresFitted():
                car = self._cars[e.driver]
                car.compound, car.tyre_age_fitted, car.tyre_first_lap = e.compound, e.age, e.first_lap
            case LapCompleted():
                self._complete_lap(self._cars[e.driver], e)

    def _set_status(self, status: str) -> None:
        self.track_status = status
        # Usually the winner has just crossed the line when the flag message arrives.
        if status == FINISHED and self._leader_crossed and self.t - self._leader_crossed < FLAG_DELAY:
            for car in self._cars.values():
                car.finished = car.laps_done == self.leader_lap

    def _complete_lap(self, car: _Car, e: LapCompleted) -> None:
        if car.finished:
            return  # cool-down lap
        car.laps_done = e.lap
        car.lap_times.append(e.lap_time)
        car.crossed_at = self._clock
        car.finished = self.track_status == FINISHED
        if e.lap > self.leader_lap:
            self._leader_lap_time = self._clock - self._leader_crossed_at
            self.leader_lap, self._leader_crossed, self._leader_crossed_at = e.lap, e.t, self._clock

    def _typical_lap(self) -> float | None:
        """Median of every car's latest lap, so it follows safety cars and rain."""
        latest = [c.lap_times[-1] for c in self._cars.values() if c.lap_times and c.lap_times[-1]]
        return median(latest) if latest else None

    def snapshot(self) -> Snapshot:
        typical = self._typical_lap()
        cars = []
        for number, c in self._cars.items():
            # The leader's latest lap is included so that nobody is overdue on a slow restart lap.
            overdue = typical is not None and (
                self._clock - c.crossed_at > STOPPED_AFTER * max(typical, self._leader_lap_time))
            cars.append(CarSnapshot(
                driver=number, code=self.info.drivers[number].code, position=c.position,
                gap_to_leader=c.gap_to_leader, gap_to_ahead=c.gap_to_ahead, laps_down=c.laps_down,
                laps_done=c.laps_done, last_lap=c.lap_times[-1] if c.lap_times else None,
                recent_laps=tuple(c.lap_times[-5:]), compound=c.compound,
                tyre_age=c.tyre_age_fitted + max(0, c.laps_done - c.tyre_first_lap + 1),
                stops=c.stops, in_pit=c.in_pit, stopped=overdue and not c.finished,
            ))
        cars.sort(key=lambda c: (c.stopped, c.position is None, c.position or 0))
        w = self.weather
        return Snapshot(
            t=self.t, lap=self.leader_lap, laps_left=max(0, self.info.scheduled_laps - self.leader_lap),
            track_status=self.track_status, raining=bool(w and w.raining),
            track_temp=w.track_temp if w else None, air_temp=w.air_temp if w else None, cars=tuple(cars),
        )
