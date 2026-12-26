# A camera's optics and sensor

`orbital_worlds.sensor` turns the linear radiance a renderer gives into the digital numbers (DN) a
camera's sensor would read, for hundreds of environments at once and without a wait for the GPU in
the step. It is for training policies and testing vision in the loop. For pictures to look at,
there is the [camera look](model.md#camera-look).

```python
import torch
from orbital_worlds import Camera, EarthRenderer, Sensor
from orbital_worlds.sensor import batch_of, body_seen, navcam, sun_seen

sensor = Sensor(navcam(), num_envs=1, K=camera.K, device="cuda", seed=7,
                k_rgb=renderer.camera_model.k)
radiance = batch_of(renderer.render(camera, when, as_tensor=True))    # (1, 3, H, W)
sun, light, earth, shine = (torch.tensor(v, dtype=torch.float32)[None] for v in (
    *sun_seen(renderer, camera, when), *body_seen(renderer, camera, when)))
frame = sensor.capture(radiance, omega_cam=omega,                     # (1, 3) rad/s
                       sun_dir=sun, sun_light=light,                  # (1, 3) each
                       earth_dir=earth, earth_light=shine)            # (1, 1024, 3) each

signal = frame.image - frame.black_level_dn            # (1, 1, H, W) DN, linear in the light
usable = ~frame.saturated                              # frame.image < frame.saturation_dn
frame.exposure_s                                       # (1,): what this frame was exposed
sensor.reset(done)                                     # a mask (B,) or indices: a new episode
```

It takes any linear radiance in the renderer's units, on the GPU, as (B, 3, H, W): an engine's
images composed over the Earth too ([Composing](assets.md)). Vectors are in the optical axes: x
right, y down, z ahead: a world vector v is `camera.rotation.T @ v`.

`sun_seen(renderer, camera, when)` gives `sun_dir` and `sun_light` together, and `body_seen` the
stray light of the sunlit Earth out of the image; both over the Moon and Mars too, and for a camera
in either frame ("ecef" or "eci").

`body_seen` is an estimate that needs no render: a Lambert sphere of the body's mean reflectance, in
1024 directions, those inside the image left out. It takes ~0.1 ms of the CPU a camera. Against the
veil of the renderers' own images around the camera (`environment`, with their clouds and air, for an
image of 40° tilted 10° over the horizontal, `navcam`'s `pst`):

| Camera | Earth | Moon | Mars |
|---|---|---|---|
| Up to 60° from the subsolar point, 0.065 radii up | 0.6 - 2.0 | 0.6 - 2.2 | 0.7 - 2.2 |
| The same, 1 radius up | 0.9 - 1.2 | 0.8 - 1.7 | 0.7 - 1.1 |
| Over the terminator, 0.065 radii up | 9 - 15 | 0.5 - 1.0 | 11 - 60 |

(the true veil over the estimate's). Over the terminator and a little into the night the lit air of
the limb, that it does not have, is most of the light. Where that matters give `earth_dir` and
`earth_light` the directions and the light of an `environment` map instead: radiance / k_rgb x solid
angle / π for each of its pixels, none for those inside the image.

## Only in the cameras that need it

A sensor belongs to a camera. In Python only the images passed to a `Sensor` are changed: make one
for each camera (or for each group of cameras alike) that stands for a real one, and take the others
through `to_srgb`. With the server each `compose` says it with `sensor`, `None` by default:

```python
wrist = server.compose(..., sequence="wrist", dt=dt, reply="raw",
                       sensor={"profile": "navcam", "omega_cam": [0.0, 0.01, 0.0]})
wrist["dn"], wrist["sensor"]                    # (H, W, 1) uint16; exposure_s, black_level_dn...
exterior = server.compose(..., sequence="exterior", dt=dt, reply="raw")["rgb"]    # as always
```

Each camera has its own profile, exposure and noise, kept for the last 32 sequences; `dt` 0 starts a
new episode
([Several cameras](several-cameras.md#pictures-and-sensors-in-one-scene)). The server puts in the
stray light of the Sun and of the Earth (Moon, Mars): `"sun_light"` and `"body_light"` are the shares
of each that the scene's own objects let through (1; 0 leaves it out). Through the server the
blur has the camera's turn, not the things' own movement, and the image comes back to the host: for
hundreds of environments use `Sensor` in the training's process.

## Profiles

`navcam()` (monochrome), `navcam(mono=False)` (three values a pixel; there is no colour mosaic) and
`ideal()` (none of the effects) are `SensorProfile`s; another sensor is one with other numbers, and
an ablation one with a stage off:

```python
navcam(f_number=2.8, qe=(0.3, 0.55, 0.45), full_well_e=30000, read_e=4.0)
navcam(motion_blur=False, blooming="none")
navcam(auto_exposure=None, exposure_s=1e-3)            # a fixed exposure
```

**`navcam`'s figures are round values of the usual order, not a product's**, the stray light's most
of all: put in those of the data sheet and of the camera's calibration before drawing conclusions
about a real one.

## The stages

| Stage | Model | Switch |
|---|---|---|
| Photoelectrons | The Sun's photon irradiance in three bands (400-500, 500-580, 580-700 nm; a 5772 K blackbody), the panel's radiance through an f/N lens (π T L / 4N²), the pixel's area and quantum efficiency | - |
| Motion blur | The mean over the exposure, centred on the image's instant: the camera's turn by a homography at each of `blur_samples` instants, things that move by the flow (`rigid_flow`) | `motion_blur` |
| Lens | A Gaussian of its own blur and of the diffraction (σ = √2/π λN, the Airy pattern's light and peak), and a halo if asked | `psf` |
| Stray light | The Sun's irradiance on the lens times the point source transmittance `pst` at its angle from the axis, uniform over the image; the bright Earth's out of the image likewise, in parts (`earth_dir`, `body_seen`) | `stray_light` |
| Dark current, fixed pattern | Electrons in proportion to the exposure; gains (PRNU) and dark currents (DSNU) of each pixel, the same in every frame | `dark`, `fixed_pattern` |
| Shot noise | Poisson: exact up to a mean of 16 e⁻, above it the normal corrected for the skewness and rounded | `shot_noise` |
| Saturation | The full well; the charge over it lost, along the column (a CCD) or to the pixels around | `saturate`, `blooming` |
| Reading | Gaussian read noise, the gain, the black level and the ADC's rounding and limits | `read_noise`, `quantise` |

`frame.saturation_dn` is a little under the ADC's last code, by five sigma of the read noise: a full
well does not read less.

Without motion the blur costs nothing: when `omega_cam` and `flow_px_s` are left out, or are on the
host and too small to show in the longest exposure. On the GPU their size is not known without
waiting for it: there each environment that moves less than 0.05 px comes out untouched.

## The automatic exposure

After each frame it sets the next one's exposure, for each environment on its own: of the pixels
with a signal, the 90th percentile is taken to half the full scale, by part of the error in stops,
within limits and with hysteresis (`AutoExposure`). `exposure_s=` in a `capture` overrides it.

Signal is what stands at least twice over the background (the image's darkest quarter): neither
black space nor the Sun's veil over it counts. It favours the bright: a scene that fills the image,
with a few clouds over twice as bright, is exposed for the clouds. After burning, the exposure does
not go back there until the brightness has changed by a stop: the mean's, weighted as the metering is,
or that of the brightest pixels (`min_lit` of them).

A bright limb still takes the exposure from a small dim target: with the target's pixels
(`target_mask`), `target_weight` is its share of the metering whatever its size, 1 being the target
alone. **The mask must be one the real system would have** (its own estimate of the target, not the
simulator's truth) for what is learnt with it to carry over.

**A far target of a few pixels** needs its own setting. What covers less than `min_lit` of the image
(2e-4: 61 pixels of 640 x 480) is taken for an empty scene: the exposure opens until the target
burns and its charge spreads, closes, and opens again, with the target saturated in most frames.
For a far approach use one of:

- `navcam(auto_exposure=AutoExposure(min_lit=1e-5))`: 3 pixels of 640 x 480. Targets of 2 to 15
  pixels then settle without burning. `min_lit` is a share: for n pixels, n / (width x height).
- `target_mask`, with those pixels: the target's weight does not depend on its size.
- a fixed exposure: `navcam(auto_exposure=None, exposure_s=2e-4)`, or `exposure_s=` in `capture`.

## Random numbers

They are hashes of the seed, the environment's number, the episode, the step and the pixel. The same
seed gives the same images; an environment has the same noise alone or in any batch
(`first_env` when they are shared out among several sensors), and `reset(envs, episode=n)` draws an
episode again. The convolutions may differ in their last bit with the size of the batch, which moves
a pixel in a thousand, at most, by a DN.

## Cost

`python examples/sensor_benchmark.py` on an RTX 5080 (WSL 2, PyTorch 2.9.1, Warp 1.19), monochrome with
every stage of `navcam`: the milliseconds of a step, and with 8 px of blur from the camera's turn and
the target's movement. Other work kept some of the CPU's cores busy: the times under ~5 ms, mostly
the CPU's, vary by up to twice between runs.

| Image | B = 1 | B = 16 | B = 64 | B = 256 |
|---|---|---|---|---|
| 128 x 128 | 1.9 / 2.7 | 1.9 / 2.4 | 1.6 / 1.9 | 1.6 / 2.4 |
| 256 x 256 | 1.8 / 2.2 | 1.9 / 3.3 | 2.7 / 5.2 | 7.3 / 10.5 |
| 640 x 480 | 3.1 / 3.8 | 3.2 / 4.0 | 10.0 / 13.7 | 40 / 55 |

Up to ~64 images of 256 x 256 the time is mostly the CPU's, to launch the step (1.5 - 5 ms, whatever
the batch); it does not wait for the GPU. That is with Warp (`pip install orbital-worlds[fast]`);
PyTorch alone gives the same images several times slower. `--stages` tells what each one adds.

## What it does not do

- The blur is made from one image: what a moving thing uncovers is filled with what is beside it,
  and the camera's translation enters only through the flow. Smears of more pixels than
  `blur_samples` show steps, and what a thing smears further than `blur_reach_px` out of its edge may
  be cut.
- Without a `target_mask`, a glint of a few pixels hundreds of times brighter than a sunlit white
  panel can hold the automatic exposure at its minimum, the target too dark to be metered.
- A NaN in the radiance is taken as black, not marked; an infinity as brighter than the Sun's disc.
- Light saturated in the input (a disc of the Sun drawn with less than its radiance) stays so: the
  veil of a Sun inside the image is `pst`'s at its smallest angle, not a drawn flare.
- The veil is uniform: no ghosts nor gradients. No vignetting or distortion, rolling shutter, colour
  mosaic, cosmic rays, hot pixels or non-linear response near the full well.
- The three bands stand for the spectrum: a sensor sensitive past 700 nm is not covered.

`tests/test_sensor.py` checks the electrons against the chain by hand, the linearity, the light kept by
the lens, the turn and the blooming, the noise's distributions, the exposure through eclipses and
limbs, and that a step on the GPU does not wait.
