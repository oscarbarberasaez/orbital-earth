# Changelog

All notable changes to orbital-earth. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [2.0.0] - unreleased

The images change: the clouds are shaded from a radiative-transfer table instead of the
two-stream model, and the engines' examples take presets.

### Added

- **Cloud reflectance from a DISORT+Mie table** (`cloud_shading="table"`, the default).
  - Mie for water droplets, with r_eff 10 µm and v_eff 0.1.
  - DISORT with 128 streams.
  - Exact single scattering.
  - Multiple scattering on a (τ, θ0, θ, φ) grid.
  - The VIIRS reflectance is inverted to optical depth at the satellite's own Sun.
  - **Accuracy:** median 0.66 % and p95 4.4 % against DISORT at 2160 points off the grid. The two-stream model at the same points had a median of 28 %.
  - **Cost:** ≤ 0.4 ms per 1080p view.
  - The table ships with the package. `orbital_earth/data/cloud_table.py` rebuilds it (extra `table`).
- **The Warp backend**, `EarthRenderer(backend="warp")` / `--backend warp` (`orbital_earth.fast`), with two qualities:
  - `quality="exact"`: the PyTorch image, up to rounding;
  - `quality="realtime"`: the air read from tables of the exact march, for video at about 30 fps.
  - It runs on CUDA graphs and tiled patches with prefetch.
- **The render server (`orbital-earth serve`)** for engines in a closed loop:
  - shared memory on Windows;
  - reuse of the composed Earth's rays from frame to frame (`--reuse world`);
  - patch handover (`--handover prefetch|single`);
  - `--tiled-px`.
- **Reference images** (`tests/test_reference_images.py`): five small CPU views of a synthetic
  Earth held to stored float32 radiance in every CI job, torch and Warp each with its own
  tolerance; `tests/data/make_references.py` rebuilds them. docs/model.md gives what was
  measured between runs, operating systems, dependency versions, CPU and GPU, torch and Warp.
- **Presets `iterate` and `production`** in the Blender, MuJoCo and Isaac Sim examples.
- **Several vehicles in one step**: one scene in Blender and MuJoCo; Isaac Sim's stage is built with `pxr`.
- **`examples/isaac_vehicles.py`, plus docs:** `docs/multisatellite.md`, `docs/blender-multisatellite.md` and `docs/isaac-multisatellite.md`.

### Changed

- `EarthRenderer` takes `globe` and `patch` by position and the rest of its settings by keyword
  only (`EarthRenderer(globe, tiles=..., backend="warp")`): 1.0.0 accepted
  `EarthRenderer(globe, patch, "cuda")`, which now raises a `TypeError`.
- The clouds' brightness changes most for thin clouds and for oblique views, where the two-stream model departed most from DISORT; seen from the side, thick clouds come out about 5 % darker (median over a frame). `cloud_shading="two_stream"` restores the 1.0.0 shading, for ablations.
- The Sun's irradiance follows the Earth-Sun distance: the units (`k_rgb`) are set at 1 AU and
  the renderer lights the Earth and the Moon with `(1 AU / R)²` of the date
  (`orbital_earth.frames.sun_irradiance`, new; `sun_distance` in AU), 0.967 to 1.034 over the
  year. The engines' examples scale their sun by it, so the earthshine keeps its ratio to the
  Sun. On 2026-09-22 the images are 0.75 % darker than with 1.0.0.
- A camera that looks straight down gets the north up instead of an error.
- A tiled patch given up at a handover returns to the GPU memory pool.

### Removed

- `examples/render_view.py` (`orbital-earth render` renders a view).
- The Blender and MuJoCo 720p demo videos in `docs/media`. They are replaced by `engines_sunrise.mp4`.

## [1.0.0] - 2026-11-30

First public release:
- the PyTorch renderer;
- the global and tiled products built from NASA GIBS (VIIRS), Blue Marble, Black Marble, ETOPO, GFS winds and OSI SAF sea ice;
- the atmosphere with multiple scattering, the night side and the sea glint;
- the camera's exposure checked against 35 ISS photographs;
- the Blender, MuJoCo and Isaac Sim examples.

[2.0.0]: https://github.com/oscarbarberasaez/orbital-earth/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/oscarbarberasaez/orbital-earth/releases/tag/v1.0.0
