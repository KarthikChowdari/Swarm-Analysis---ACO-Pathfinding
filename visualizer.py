from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pygame

from logic import ACSPathfinder


@dataclass
class VisualConfig:
    width: int = 800
    height: int = 600
    city_radius: int = 5
    background_color: Tuple[int, int, int] = (18, 18, 22)
    city_color: Tuple[int, int, int] = (245, 245, 245)
    trail_color: Tuple[int, int, int] = (80, 180, 255)
    best_path_color: Tuple[int, int, int] = (255, 210, 90)
    text_color: Tuple[int, int, int] = (240, 240, 240)
    fps: int = 60


class ACOVisualizer:
    def __init__(self, solver: ACSPathfinder, config: VisualConfig | None = None) -> None:
        self.solver = solver
        self.config = config or VisualConfig()
        pygame.init()
        pygame.display.set_caption("ACO Pathfinding Visualization")
        self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        self.config.width, self.config.height = self.screen.get_size()
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", max(26, self.config.width // 60))
        self.small_font = pygame.font.SysFont("consolas", max(20, self.config.width // 85))
        self.tiny_font = pygame.font.SysFont("consolas", max(17, self.config.width // 105))
        self.running = True
        self.pause = True
        self.show_help_panel = True
        self.show_labels = True
        self.selected_city: int | None = 0
        self.show_distance_panel = True
        self.city_count = 20
        # Pace: 10 iterations per 5 seconds => 2 iterations / second
        self._seconds_per_iteration = 5.0 / 10.0
        self._iteration_time_accum = 0.0
        self.ant_anim_phase = 0.0
        self.reset_button = pygame.Rect(self.config.width - 170, 12, 130, 40)
        self.toggle_button = pygame.Rect(self.config.width - 320, 12, 130, 40)
        self.exit_button = pygame.Rect(self.config.width - 470, 12, 130, 40)
        self.city_slider = pygame.Rect(20, 76, 260, 10)
        self.dragging_city_slider = False
        self.distance_report_path = Path("distances_matrix.txt")
        # Re-seed cities to fullscreen bounds so the map uses the available space.
        self._reset_map()
        self._save_distance_matrix_report()

    def _reset_map(self) -> None:
        cities = ACSPathfinder.generate_random_cities(
            count=self.city_count, width=self.config.width, height=self.config.height, margin=55
        )
        self.solver.set_cities(cities)
        self.pause = True
        self.selected_city = 0
        self._iteration_time_accum = 0.0
        self._save_distance_matrix_report()

    def _slider_handle_x(self, slider: pygame.Rect, value: int, vmin: int, vmax: int) -> int:
        if vmax == vmin:
            return slider.x
        t = (value - vmin) / (vmax - vmin)
        return int(slider.x + t * slider.width)

    def _value_from_slider(self, slider: pygame.Rect, x: int, vmin: int, vmax: int) -> int:
        t = np.clip((x - slider.x) / slider.width, 0.0, 1.0)
        return int(round(vmin + t * (vmax - vmin)))

    def _draw_sliders(self) -> None:
        pygame.draw.rect(self.screen, (70, 70, 90), self.city_slider, border_radius=4)
        city_x = self._slider_handle_x(self.city_slider, self.city_count, 10, 20)
        pygame.draw.circle(self.screen, (220, 220, 240), (city_x, self.city_slider.centery), 7)

        city_text = self.tiny_font.render(
            f"City Count: {self.city_count} (applies on Reset)", True, self.config.text_color
        )
        self.screen.blit(city_text, (20, 54))

    def _draw_live_ants(self) -> None:
        if not self.solver.last_tours:
            return
        max_ants = min(8, len(self.solver.last_tours))
        n = self.solver.num_cities
        if n < 2:
            return
        for ant_idx in range(max_ants):
            tour = self.solver.last_tours[ant_idx]
            phase = (self.ant_anim_phase + ant_idx * 0.4) % n
            edge_idx = int(phase)
            frac = phase - edge_idx
            from_city = tour[edge_idx]
            to_city = tour[(edge_idx + 1) % n]
            p1 = self.solver.cities[from_city]
            p2 = self.solver.cities[to_city]
            x = float(p1[0] + frac * (p2[0] - p1[0]))
            y = float(p1[1] + frac * (p2[1] - p1[1]))
            pygame.draw.circle(self.screen, (255, 110, 110), (int(x), int(y)), 4)

    def _save_distance_matrix_report(self) -> None:
        matrix = self.solver.distance_matrix
        header = ",".join([f"C{i:02d}" for i in range(self.solver.num_cities)])
        lines = [f",{header}"]
        for i in range(self.solver.num_cities):
            row = ",".join([f"{matrix[i, j]:.2f}" for j in range(self.solver.num_cities)])
            lines.append(f"C{i:02d},{row}")
        self.distance_report_path.write_text("\n".join(lines), encoding="utf-8")

    def _pick_city_at_position(self, pos: Tuple[int, int]) -> int | None:
        px, py = pos
        radius = self.config.city_radius + 5
        radius_sq = radius * radius
        for idx, (x, y) in enumerate(self.solver.cities):
            dx = px - int(x)
            dy = py - int(y)
            if dx * dx + dy * dy <= radius_sq:
                return idx
        return None

    def _draw_pheromone_trails(self) -> None:
        pheromone = self.solver.pheromone_matrix
        max_tau = float(np.max(pheromone))
        if max_tau <= 0.0:
            return
        min_visible_tau = 0.15 * max_tau

        trail_surface = pygame.Surface(
            (self.config.width, self.config.height), pygame.SRCALPHA
        )
        n = self.solver.num_cities
        cities = self.solver.cities
        for i in range(n):
            for j in range(i + 1, n):
                tau = pheromone[i, j]
                if tau <= min_visible_tau:
                    continue
                # Normalize and map to alpha range for visual clarity.
                intensity = tau / max_tau
                alpha = int(20 + 235 * np.clip(intensity, 0.0, 1.0))
                x1, y1 = cities[i]
                x2, y2 = cities[j]
                pygame.draw.line(
                    trail_surface,
                    (*self.config.trail_color, alpha),
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    1,
                )
        self.screen.blit(trail_surface, (0, 0))

    def _draw_best_tour(self) -> None:
        if not self.solver.best_tour:
            return
        points = [
            (int(self.solver.cities[idx][0]), int(self.solver.cities[idx][1]))
            for idx in self.solver.best_tour
        ]
        if len(points) > 1:
            pygame.draw.lines(self.screen, self.config.best_path_color, True, points, 2)

    def _draw_cities(self) -> None:
        for idx, (x, y) in enumerate(self.solver.cities):
            pygame.draw.circle(
                self.screen,
                self.config.city_color,
                (int(x), int(y)),
                self.config.city_radius,
            )
            if idx == self.solver.start_city:
                pygame.draw.circle(
                    self.screen,
                    (255, 145, 80),
                    (int(x), int(y)),
                    self.config.city_radius + 4,
                    2,
                )
            if self.show_labels:
                label = self.tiny_font.render(f"C{idx:02d}", True, (205, 220, 235))
                self.screen.blit(label, (int(x) + 8, int(y) - 18))

    def _draw_overlays(self) -> None:
        best_distance = (
            f"{self.solver.best_distance:.2f}"
            if np.isfinite(self.solver.best_distance)
            else "N/A"
        )
        status_text = (
            f"Status: Completed ({self.solver.iteration} Iterations)"
            if self.solver.is_completed
            else f"Iteration: {self.solver.iteration}"
        )
        info = self.font.render(
            f"Best Distance: {best_distance}    {status_text}",
            True,
            self.config.text_color,
        )
        self.screen.blit(info, (16, 16))

        toggle_label = "Start" if self.pause else "Pause"
        pygame.draw.rect(self.screen, (45, 45, 60), self.toggle_button, border_radius=6)
        pygame.draw.rect(self.screen, (140, 140, 165), self.toggle_button, 1, border_radius=6)
        toggle_text = self.small_font.render(toggle_label, True, self.config.text_color)
        self.screen.blit(toggle_text, (self.toggle_button.x + 36, self.toggle_button.y + 9))

        pygame.draw.rect(self.screen, (45, 45, 60), self.reset_button, border_radius=6)
        pygame.draw.rect(self.screen, (140, 140, 165), self.reset_button, 1, border_radius=6)
        label = self.small_font.render("Reset (R)", True, self.config.text_color)
        self.screen.blit(label, (self.reset_button.x + 15, self.reset_button.y + 9))

        pygame.draw.rect(self.screen, (45, 45, 60), self.exit_button, border_radius=6)
        pygame.draw.rect(self.screen, (140, 140, 165), self.exit_button, 1, border_radius=6)
        exit_label = self.small_font.render("Exit (Esc)", True, self.config.text_color)
        self.screen.blit(exit_label, (self.exit_button.x + 12, self.exit_button.y + 9))

        state = "[PAUSED]" if self.solver.is_completed or self.pause else "[RUNNING]"
        state_surface = self.small_font.render(state, True, self.config.text_color)
        state_rect = state_surface.get_rect(
            bottomright=(self.config.width - 12, self.config.height - 12)
        )
        self.screen.blit(state_surface, state_rect)

        explain = self.tiny_font.render(
            "Goal: shortest closed tour visiting all cities once and returning to Start city.",
            True,
            (190, 190, 205),
        )
        self.screen.blit(explain, (12, self.config.height - 24))

        hint = self.tiny_font.render(
            "Click city | L labels | D distances | H help box | distances_matrix.txt",
            True,
            (170, 170, 185),
        )
        self.screen.blit(hint, (12, self.config.height - 48))

        if self.show_distance_panel:
            self._draw_distance_panel()
        self._draw_sliders()

        if self.show_help_panel:
            lines = [
                "ACO TSP Visualizer",
                "1) Click a city to set Start (orange ring).",
                "2) Press SPACE or click Start to run, Pause to inspect.",
                "3) Press R new map, L labels, D distances, H hide this box, Esc exit.",
                "4) Drag city-count slider (10–20 cities); applies on Reset.",
            ]
            line_surfaces = []
            max_w = 0
            for line_idx, text in enumerate(lines):
                color = (255, 230, 170) if line_idx == 0 else (230, 230, 235)
                line_surface = self.small_font.render(text, True, color)
                line_surfaces.append(line_surface)
                max_w = max(max_w, line_surface.get_width())

            panel_pad_x = 14
            panel_pad_y = 10
            line_gap = 8
            panel_w = min(max_w + panel_pad_x * 2, self.config.width - 32)
            panel_h = (
                panel_pad_y * 2
                + sum(surface.get_height() for surface in line_surfaces)
                + line_gap * (len(line_surfaces) - 1)
            )

            panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
            panel.fill((10, 10, 16, 228))
            y = panel_pad_y
            for line_surface in line_surfaces:
                panel.blit(line_surface, (panel_pad_x, y))
                y += line_surface.get_height() + line_gap

            panel_y = self.city_slider.bottom + 24
            self.screen.blit(panel, (16, panel_y))

    def _draw_distance_panel(self) -> None:
        if self.selected_city is None or self.solver.num_cities == 0:
            return
        panel_width = min(420, self.config.width - 40)
        panel_height = min(self.config.height - 130, 560)
        panel_x = self.config.width - panel_width - 20
        panel_y = 70
        panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel.fill((10, 10, 16, 220))

        title = self.small_font.render(
            f"Distances from City {self.selected_city}", True, (255, 230, 170)
        )
        panel.blit(title, (12, 10))

        y = 44
        line_h = 24
        distances = self.solver.distance_matrix[self.selected_city]
        for idx in range(self.solver.num_cities):
            if idx == self.selected_city:
                continue
            if y + line_h > panel_height - 8:
                more = self.tiny_font.render("... click another city for more", True, (170, 170, 185))
                panel.blit(more, (12, panel_height - 24))
                break
            text = self.tiny_font.render(
                f"C{self.selected_city:02d} -> C{idx:02d} : {distances[idx]:7.2f}",
                True,
                (230, 230, 235),
            )
            panel.blit(text, (12, y))
            y += line_h

        self.screen.blit(panel, (panel_x, panel_y))

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                if event.key == pygame.K_r:
                    self._reset_map()
                elif event.key == pygame.K_l:
                    self.show_labels = not self.show_labels
                elif event.key == pygame.K_d:
                    self.show_distance_panel = not self.show_distance_panel
                elif event.key == pygame.K_h:
                    self.show_help_panel = not self.show_help_panel
                elif event.key == pygame.K_SPACE:
                    self.pause = not self.pause
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.city_slider.collidepoint(event.pos):
                    self.dragging_city_slider = True
                    self.city_count = self._value_from_slider(self.city_slider, event.pos[0], 10, 20)
                    continue
                if self.toggle_button.collidepoint(event.pos):
                    self.pause = not self.pause
                    continue
                if self.reset_button.collidepoint(event.pos):
                    self._reset_map()
                    continue
                if self.exit_button.collidepoint(event.pos):
                    self.running = False
                    continue
                city_index = self._pick_city_at_position(event.pos)
                if city_index is not None:
                    self.solver.set_start_city(city_index)
                    self.selected_city = city_index
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.dragging_city_slider = False
            elif event.type == pygame.MOUSEMOTION and self.dragging_city_slider:
                self.city_count = self._value_from_slider(self.city_slider, event.pos[0], 10, 20)

    def run(self) -> None:
        while self.running:
            self._handle_events()

            dt_ms = self.clock.tick(self.config.fps)
            dt = dt_ms / 1000.0

            if not self.pause and not self.solver.is_completed:
                self._iteration_time_accum += dt
                while (
                    self._iteration_time_accum >= self._seconds_per_iteration
                    and not self.solver.is_completed
                ):
                    self.solver.run_iteration()
                    self._iteration_time_accum -= self._seconds_per_iteration

            n_cities = max(self.solver.num_cities, 1)
            self.ant_anim_phase = (self.ant_anim_phase + dt * 0.35) % n_cities

            self.screen.fill(self.config.background_color)
            self._draw_pheromone_trails()
            self._draw_best_tour()
            self._draw_live_ants()
            self._draw_cities()
            self._draw_overlays()
            pygame.display.flip()

        pygame.quit()
