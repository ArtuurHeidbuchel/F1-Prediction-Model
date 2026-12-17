"""The event vocabulary the in-race model understands.

`t` is always the moment an event became KNOWABLE, not the moment it describes: a lap time is
known when the lap ends, a pit stop's duration when the car leaves the pit lane. A source, recorded
or live, only has to yield these events in time order; nothing downstream knows where they came from.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator, Protocol

# Track status values
PRE_RACE, GREEN, SAFETY_CAR, VSC, RED, FINISHED = "PRE_RACE", "GREEN", "SC", "VSC", "RED", "FINISHED"


@dataclass(frozen=True)
class Driver:
    number: int
    code: str  # e.g. VER
    name: str
    team: str


@dataclass(frozen=True)
class RaceInfo:
    """What is known before the start."""
    session_key: int
    year: int
    circuit: str
    start: datetime  # scheduled
    scheduled_laps: int
    drivers: dict[int, Driver] = field(hash=False)


@dataclass(frozen=True)
class Event:
    t: datetime


@dataclass(frozen=True)
class TrackStatus(Event):
    status: str


@dataclass(frozen=True)
class Weather(Event):
    air_temp: float | None
    track_temp: float | None
    raining: bool


@dataclass(frozen=True)
class PositionChanged(Event):
    driver: int
    position: int


@dataclass(frozen=True)
class GapUpdated(Event):
    driver: int
    to_leader: float | None  # seconds; None when lapped or unknown
    to_ahead: float | None
    laps_down: int


@dataclass(frozen=True)
class PitEntered(Event):
    driver: int


@dataclass(frozen=True)
class PitExited(Event):
    driver: int
    duration: float | None  # seconds in the pit lane; None if the stop was rebuilt from tyre data
    stoppage: bool  # the car was waiting out a red flag, so `duration` says nothing about the stop


@dataclass(frozen=True)
class TyresFitted(Event):
    """Starting tyres, or new ones after a stop. A drive-through penalty has no such event."""
    driver: int
    compound: str
    age: int  # laps already on the set
    first_lap: int  # first lap driven on it


@dataclass(frozen=True)
class TimePenalty(Event):
    """A 5 or 10 second penalty: served at the next pit stop, or else added after the race."""
    driver: int
    seconds: int
    served: bool  # False when it is given, True when race control reports it as served


@dataclass(frozen=True)
class LapCompleted(Event):
    driver: int
    lap: int
    lap_time: float | None  # None when the feed has no time for this lap
    pit_out: bool  # the lap started in the pit lane


# Order for events with the same timestamp. Laps come last, so the snapshot taken when the leader
# crosses the line already includes everything else known at that instant.
_ORDER = {c: i for i, c in enumerate(
    (TrackStatus, Weather, PositionChanged, GapUpdated, PitEntered, PitExited, TyresFitted,
     TimePenalty, LapCompleted)
)}


def sort_key(e: Event) -> tuple:
    return e.t, _ORDER[type(e)], getattr(e, "driver", 0), getattr(e, "lap", 0)


class EventSource(Protocol):
    """Anything that can drive the model: a recorded race now, a live feed later."""
    info: RaceInfo

    def __iter__(self) -> Iterator[Event]: ...
