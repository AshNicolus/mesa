"""People live somewhere in a city, and also have a place in the space of opinions."""
import numpy as np

from mesa import Agent, Model
from mesa.discrete_space import OrthogonalMooreGrid
from mesa.experimental.continuous_space import ContinuousSpace
from mesa.experimental.locations import CellLocation, ContinuousLocation


class Citizen(Agent):
    home = CellLocation("city")  # a cell of model.city
    view = ContinuousLocation("opinion")  # a point in model.opinion

    def __init__(self, model, home, view):
        super().__init__(model)
        self.home = home
        self.view = view

    def step(self):
        neighbors = self.home.neighborhood.agents
        if not neighbors:
            return
        distances, neighbors = self.model.opinion.calculate_distances(self.view, neighbors)
        close = distances < self.model.tolerance
        if close.mean() < 0.5:  # most neighbors think differently, so move house
            self.home = self.model.city.select_random_empty_cell()
        elif close.any():  # talk with someone who isn't too different
            other = self.random.choice([n for n, c in zip(neighbors, close) if c])
            self.view += 0.2 * (other.view - self.view)


class Town(Model):
    def __init__(self, size=30, people=700, tolerance=0.6, rng=None):
        super().__init__(rng=rng)
        self.tolerance = tolerance
        self.city = OrthogonalMooreGrid((size, size), torus=True, capacity=1, random=self.random)
        self.opinion = ContinuousSpace([[-1, 1], [-1, 1]], random=self.random)
        homes = self.random.sample(self.city.all_cells.cells, people)
        Citizen.create_agents(self, people, homes, self.rng.uniform(-1, 1, (people, 2)))

    def step(self):
        self.agents.shuffle_do("step")
