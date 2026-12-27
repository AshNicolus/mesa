"""The missions of an airtanker, once as a chain of actions and once with ticks.

A plane taxis, takes off, flies to the fire, drops, flies back, lands, taxis and
refills. The stages, times and speeds are those of a FireHerc in
https://github.com/oabyad1/ABM-MCTS-GPU-Framework (airtankeragent.py). The tick
version is written again from its rules: a stage or a trip ends at the first step
after it's done, and a plane has arrived when it's closer than one step.

``Trip`` follows the one by HarshDubey23 in
https://github.com/mesa/mesa/pull/5290#issuecomment-8123548133
"""

# ruff: noqa: D102, D107

import copy
import math
from statistics import mean

import numpy as np

from mesa import Agent, Model
from mesa.experimental.actions import Action, HasActions
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import ContinuousLocation

DAY = 24 * 60  # minutes
SPEED = 300 * 0.51444 * 60  # 300 knots, in meters per minute
TAXI, TAKE_OFF, CRUISE, LANDING = 2, 20, 11, 5  # fuel per minute
TANK = 6716


class Stage(Action):
    """A task that takes time and burns fuel."""

    def __init__(self, plane, duration, burn=0):
        super().__init__(plane, duration)
        self.burn = burn

    def on_progress(self, delta):
        self.agent.fuel -= self.burn * self.duration * delta


class Trip(Stage):
    """Fly to a point in a straight line."""

    def __init__(self, plane, target, speed):
        self.start, self.target = plane.position, np.asarray(target, dtype=float)
        super().__init__(plane, math.dist(self.start, self.target) / speed, CRUISE)

    def on_progress(self, delta):
        super().on_progress(delta)
        self.agent.position = self.start + self.progress * (self.target - self.start)


class Drop(Stage):
    """Drop the load on the fire."""

    def on_complete(self):
        self.agent.drops.append(self.model.time)


class Refill(Stage):
    """Load water, and also fuel if the tank is almost empty."""

    def __init__(self, plane):
        self.refuel = plane.fuel < 0.3 * TANK
        super().__init__(plane, 20 if self.refuel else 12)

    def on_complete(self):
        if self.refuel:
            self.agent.fuel = TANK


MISSION = [
    lambda plane: Stage(plane, 5, TAXI),
    lambda plane: Stage(plane, 8, TAKE_OFF),
    lambda plane: Trip(plane, plane.model.area.fire, SPEED),
    lambda plane: Trip(plane, plane.model.area.drop_point(), 0.8 * SPEED),
    lambda plane: Drop(plane, 5, CRUISE),
    lambda plane: Trip(plane, plane.model.area.base, SPEED),
    lambda plane: Stage(plane, 5, LANDING),
    lambda plane: Stage(plane, 5, TAXI),
    Refill,
]


class Airtanker(HasActions, Agent):
    """A plane that starts the next stage of its mission when one is done."""

    position = ContinuousLocation("air")

    def __init__(self, model):
        super().__init__(model)
        self.position, self.fuel, self.drops, self.stage = model.area.base, TANK, [], -1
        self.on_idle(None)

    def on_idle(self, previous):
        self.stage = (self.stage + 1) % len(MISSION)
        self.start_action(MISSION[self.stage](self))


class Area:
    """The base, the fire and the points to drop, the same for both versions."""

    def __init__(self, distance, seed):
        self.base, self.fire = (0.0, 0.0), (float(distance), 0.0)
        self.points = np.random.default_rng(seed)

    def drop_point(self):
        """Return a point 1 to 3 km from where the plane reaches the fire."""
        angle, away = self.points.uniform(0, math.tau), self.points.uniform(1000, 3000)
        x, y = self.fire
        return x + away * math.cos(angle), y + away * math.sin(angle)


class Wildfire(Model):
    """One plane and one fire."""

    def __init__(self, distance, seed):
        super().__init__(rng=seed)
        self.area = Area(distance, seed)
        self.air = ContinuousSpace([[-1e6, 1e6], [-1e6, 1e6]], random=self.random)
        self.plane = Airtanker(self)


TRIPS = ("to fire", "to drop", "back")
# Each stage with its time in minutes and the fuel it burns per minute
STAGES = {
    "taxi": (5, TAXI),
    "take off": (8, TAKE_OFF),
    "to fire": (None, CRUISE),
    "to drop": (None, 0.8 * CRUISE),
    "drop": (5, CRUISE),
    "back": (None, CRUISE),
    "landing": (5, LANDING),
    "taxi in": (5, TAXI),
    "refill": (12, 0),
    "ready": (0, 0),
}


class TickAirtanker:
    """The same plane with ticks, with the rules of the original."""

    def __init__(self, distance, seed, tick):
        self.area = Area(distance, seed)
        self.tick, self.time, self.position = tick, 0, self.area.base
        self.fuel, self.drops, self.spent = TANK, [], 0
        self.stage, self.done = "ready", True

    def step(self):
        length = SPEED * self.tick
        self.fuel -= STAGES[self.stage][1] * self.tick
        if self.stage in TRIPS:
            self.done = math.dist(self.position, self.target) <= length
        if self.done:
            names = list(STAGES)
            self.stage = names[(names.index(self.stage) + 1) % len(names)]
            self.done = False
            if self.stage == "to drop":
                self.target = self.area.drop_point()
            elif self.stage in TRIPS:
                self.target = getattr(
                    self.area, "base" if self.stage == "back" else "fire"
                )
        if self.stage in TRIPS:
            length *= 0.8 if self.stage == "to drop" else 1
            share = min(1, length / max(math.dist(self.position, self.target), 1e-9))
            pairs = zip(self.position, self.target)
            self.position = tuple(p + share * (t - p) for p, t in pairs)
        else:
            refuel = self.stage == "refill" and self.fuel < 0.3 * TANK
            self.spent += self.tick
            if self.spent >= (20 if refuel else STAGES[self.stage][0]):
                self.spent, self.done = 0, True
                if self.stage == "drop":
                    self.drops.append(self.time + self.tick)
                elif refuel:
                    self.fuel = TANK
        self.time += self.tick


def with_actions(distance, seed):
    """Return the times of all drops in a day."""
    model = Wildfire(distance, seed)
    model.run_until(DAY)
    return model.plane.drops


def with_ticks(distance, seed, tick):
    """Return the times of all drops in a day."""
    plane = TickAirtanker(distance, seed, tick)
    while plane.time < DAY:
        plane.step()
    return plane.drops


if __name__ == "__main__":
    print("Drops per day, and minutes until the first one (mean of 20 seeds)")
    print("  km   tick of 1 min   tick of 5 min   tick of 10 min   actions")
    for km in (10, 20, 30, 50, 80):
        runs = [[with_ticks(km * 1000, s, t) for s in range(20)] for t in (1, 5, 10)]
        runs.append([with_actions(km * 1000, s) for s in range(20)])
        cells = (f"{mean(map(len, r)):5.1f} {mean(d[0] for d in r):6.1f}" for r in runs)
        print(f"{km:4}   " + "    ".join(cells))

    model = Wildfire(50_000, seed=1)
    model.run_until(16)  # on the way to the fire
    twin = copy.deepcopy(model)
    model.run_until(DAY)
    twin.run_until(DAY)
    print(
        "A copy made in flight goes on the same way:",
        model.plane.drops == twin.plane.drops,
    )
