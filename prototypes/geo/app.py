"""An interactive map of the infection model: ``solara run prototypes/geo/app.py``."""

import sys
from pathlib import Path

from mesa.visualization import Slider, SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle

sys.path.insert(0, str(Path(__file__).parent))
from sir import GeoSir

COLORS = {
    "susceptible": "tab:green",
    "infected": "tab:red",
    "recovered": "tab:blue",
    "dead": "black",
}


def look(person):
    """Draw a person where they are, and not in the middle of their neighborhood."""
    x, y = person.position
    return AgentPortrayalStyle(x=x, y=y, color=COLORS[person.state], size=10)


def hide_axes(ax):
    """Leave out the coordinates."""
    ax.set_axis_off()


model = GeoSir()
renderer = SpaceRenderer(model, space="neighborhoods")
renderer.setup_structure().setup_agents(look)
renderer.setup_property_layer(PropertyLayerStyle(colormap="Reds", vmin=0))
renderer.post_process = hide_axes

page = SolaraViz(
    model,
    renderer,
    components=[make_plot_component(COLORS)],
    model_params={"n": Slider("People", 200, 10, 1000, 10)},
    name="Infection in Toronto",
)
page  # noqa: B018
