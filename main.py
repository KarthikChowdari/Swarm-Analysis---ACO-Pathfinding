from __future__ import annotations

from logic import ACSConfig, ACSPathfinder
from visualizer import ACOVisualizer, VisualConfig


def main() -> None:
    visual_cfg = VisualConfig(width=800, height=600)
    cities = ACSPathfinder.generate_random_cities(
        count=20, width=visual_cfg.width, height=visual_cfg.height, margin=55
    )
    acs_cfg = ACSConfig(
        num_ants=30,
        alpha=1.0,
        beta=2.0,
        evaporation_rate=0.5,
        q=100.0,
    )
    solver = ACSPathfinder(cities=cities, config=acs_cfg)
    app = ACOVisualizer(solver=solver, config=visual_cfg)
    app.run()


if __name__ == "__main__":
    main()
