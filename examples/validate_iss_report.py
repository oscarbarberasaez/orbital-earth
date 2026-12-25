"""The analysis of examples/validate_iss.py: one camera curve for all the photos, each photo's
offset from it, the curve's mid-grey against CIPA DC-004 (ISO 12232), and side-by-side images
(the photo; the render exposed with the photo's own settings through the fitted curve; their
difference).

Per photo also the open sea's offset from the land's (in stops, photo over render): the blocks
of open water in the product (`--globe`: each pixel's ray met the ground where its surface is
water, as the renderer's glint finds it; without it, the blocks the photo shows dark and blue)
the photo shows cloud-free (Y < 0.25) against its reddish land blocks (R > B), through a
response fitted on the land blocks of all the photos (so the sea's rendering does not shape the
curve it is judged by). Independent of the curve's level, it tests the rendered sea against the
land beside it; but not of the curve's slope below the land's luminances, which JPEGs leave
uncertain.

    python examples/validate_iss_report.py --photos <photos> --runs <validate_iss output>
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from orbital_worlds import look

ISO_GREY_EXPOSURE = 10.0 / look.ISO_Q  # E = L t S / N^2 that CIPA DC-004 renders as 18 % grey


def srgb_to_linear(v):
    v = np.asarray(v, np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(y):
    y = np.clip(y, 0, 1)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def block_mean(img, b):
    h, w = img.shape[:2]
    h2, w2 = h // b * b, w // b * b
    x = img[:h2, :w2]
    return x.reshape(h2 // b, b, w2 // b, b, *x.shape[2:]).mean(axis=(1, 3))


def water_in_view(water_map, meta, pose, shape):
    """Pixels (H, W) whose ray meets the WGS84 ellipsoid on open water of `water_map` (a global
    equirectangular bool map), eroded by two pixels (the coasts' misregistration)."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from orbital_worlds._core import EARTH_RADIUS, POLAR_RADIUS
    from orbital_worlds.frames import E2, enu_axes, geodetic_to_ecef
    from validate_iss import SENSOR_WIDTH_MM, rotation

    h, w = shape[:2]
    ex = meta["exif"]
    fx = ex["FocalLength"] / SENSOR_WIDTH_MM.get(ex.get("Model", ""), 35.9) * w
    lat0, lon0 = meta["nadir"]
    origin = geodetic_to_ecef(lat0, lon0, meta["alt_km"] * 1000.0)
    axes = enu_axes(lat0, lon0) @ rotation(*np.radians(pose["pose_deg"]))
    v, u = np.mgrid[0:h, 0:w]
    cam = np.stack([(u + 0.5 - w / 2) / fx, (v + 0.5 - h / 2) / fx, np.ones((h, w))], -1)
    rays = cam @ axes.T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    squash = np.array([1.0, 1.0, EARTH_RADIUS / POLAR_RADIUS])  # the ellipsoid as a sphere
    o, d = origin * squash, rays * squash
    a2 = (d * d).sum(-1)
    b = (d @ o) / a2
    disc = b * b - (o @ o - EARTH_RADIUS**2) / a2
    hit = disc > 0
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    q = origin + t[..., None] * rays
    lat = np.degrees(np.arctan2(q[..., 2], np.hypot(q[..., 0], q[..., 1]) * (1 - E2)))
    lon = np.degrees(np.arctan2(q[..., 1], q[..., 0]))
    rows, cols = water_map.shape
    r = np.clip(((90.0 - lat) / 180.0 * rows).astype(int), 0, rows - 1)
    c = np.clip(((lon + 180.0) / 360.0 * cols).astype(int), 0, cols - 1)
    water = hit & water_map[r, c] & (t > 0)
    return cv2.erode(water.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photos", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--block", type=int, default=16, help="pixels averaged (misregistration)")
    p.add_argument("--exclude", default="", help="comma-separated photo IDs whose pose failed")
    p.add_argument("--globe", type=Path, help="the product rendered (its water for the sea test)")
    a = p.parse_args()
    water_map = None
    if a.globe is not None:
        surface = srgb_to_linear(cv2.imread(str(a.globe / "surface.png"))[..., ::-1])
        water_map = (surface[..., 0] < 0.035) & (surface[..., 2] > 1.2 * surface[..., 0])
        del surface
        meta = json.loads((a.photos / "photos.json").read_text())
    poses = json.loads((a.runs / "poses.json").read_text())
    excluded = [x for x in a.exclude.split(",") if x]
    poses = {k: v for k, v in poses.items() if k not in excluded}
    data = {}
    for pid in sorted(poses):
        photo = cv2.imread(str(a.photos / f"{pid}.jpg"))[..., ::-1]
        y_photo = srgb_to_linear(photo) @ look.LUMA
        e = np.load(a.runs / f"{pid}-exposure.npy")
        earth = e > 1e-3 * np.percentile(e, 99)  # not space
        earth = cv2.erode(earth.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # off the limb
        yb = block_mean(y_photo, a.block)
        eb = block_mean(e, a.block)
        mb = block_mean(earth.astype(np.float32), a.block) > 0.99
        unclipped = block_mean((photo.max(-1) < 250).astype(np.float32), a.block) > 0.99
        rgb_b = block_mean(srgb_to_linear(photo), a.block)
        if water_map is None:
            sea_b = (rgb_b[..., 2] > 1.5 * rgb_b[..., 0]) & (yb < 0.25)
            land_b = rgb_b[..., 0] > rgb_b[..., 2]
        else:
            water = water_in_view(water_map, meta[pid], poses[pid], photo.shape)
            wb = block_mean(water.astype(np.float32), a.block)
            sea_b = (wb > 0.99) & (yb < 0.25)
            land_b = (wb < 0.01) & (rgb_b[..., 0] > rgb_b[..., 2])
        ok = mb & unclipped
        data[pid] = (eb[ok], yb[ok], photo, e, sea_b[ok], land_b[ok])
    # one curve for all: medians of log Y in bins of log E, monotone, interpolated
    all_e = np.concatenate([d[0] for d in data.values()])
    all_y = np.concatenate([d[1] for d in data.values()])
    edges = np.quantile(np.log(all_e), np.linspace(0, 1, 25))
    centres, values = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (np.log(all_e) >= lo) & (np.log(all_e) < hi)
        if sel.sum() > 30:
            centres.append(np.median(np.log(all_e[sel])))
            values.append(np.median(np.log(all_y[sel])))
    centres, values = np.array(centres), np.maximum.accumulate(np.array(values))

    def curve(e):
        x = np.log(np.maximum(e, 1e-9))
        y = np.interp(x, centres, values)
        y = np.where(x < centres[0], values[0] + (x - centres[0]), y)  # linear below the data
        return np.exp(y)

    # the sea's test: a response fitted on the land blocks alone (log-linear, below the
    # shoulder), so the sea's rendering does not shape the curve it is judged by
    land_e = np.concatenate([d[0][d[5]] for d in data.values()])
    land_y = np.concatenate([d[1][d[5]] for d in data.values()])
    ok_l = land_y < 0.85
    g_land, i_land = np.polyfit(np.log(land_e[ok_l]), np.log(land_y[ok_l]), 1)
    report = {"photos": {}, "excluded": excluded}
    for pid, (e, y, photo, e_full, sea, land) in data.items():
        res = np.log2(y) - np.log2(curve(e))
        mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
        sea_land = None
        if sea.sum() >= 20 and land.sum() >= 20:
            res_l = np.log2(y) - (g_land * np.log(e) + i_land) / np.log(2)
            sea_land = round(float(np.median(res_l[sea]) - np.median(res_l[land])), 3)
        report["photos"][pid] = {"offset_stops": round(float(np.median(res)), 3),
                                 "scatter_stops": round(mad, 3),
                                 "sea_minus_land_stops": sea_land,
                                 "sea_blocks": int(sea.sum()),
                                 "settings": {k: poses[pid][k] for k in ("t", "N", "S", "f_mm")},
                                 "pose_corr": poses[pid]["corr"],
                                 "blocks": int(len(e))}  # fmt: skip
        # the render through the camera curve, per channel by the luminance's curve
        rad = np.load(a.runs / f"{pid}-radiance.npy").astype(np.float32)
        lum = rad @ look.LUMA
        y_render = curve(e_full)
        rgb = rad / np.maximum(lum, 1e-12)[..., None] * y_render[..., None]
        rgb = rgb * np.asarray(look.WHITE_BALANCE, np.float32)
        render8 = (linear_to_srgb(rgb) * 255 + 0.5).astype(np.uint8)
        diff = np.log2(np.maximum(srgb_to_linear(photo) @ look.LUMA, 1e-4)) - np.log2(
            np.maximum(y_render, 1e-4)
        )
        x = np.clip(diff, -1, 1)[..., None]  # +-1 stop: red where the photo is brighter
        red, blue, white = (np.array(c, np.float32) for c in ((200, 40, 40), (40, 80, 200),
                                                              (245, 245, 245)))  # fmt: skip
        diff8 = np.where(x > 0, white + x * (red - white), white - x * (blue - white))
        diff8 = diff8.astype(np.uint8)
        diff8[e_full <= 1e-3 * np.percentile(e_full, 99)] = 0
        strip = np.hstack([photo, np.full((photo.shape[0], 6, 3), 255, np.uint8), render8,
                           np.full((photo.shape[0], 6, 3), 255, np.uint8), diff8])  # fmt: skip
        s = report["photos"][pid]["settings"]
        label = (
            f"{pid}  1/{round(1 / s['t'])} s  f/{s['N']:g}  ISO {s['S']:g}  {s['f_mm']:g} mm   "
            f"offset {report['photos'][pid]['offset_stops']:+.2f} stops"
        )
        bar = np.full((34, strip.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        legend = ("foto ISS | render (exposicion EXIF + curva) | diferencia (azul: render mas "
                  "claro, rojo: foto)")
        cv2.putText(bar, legend, (strip.shape[1] - 860, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (90, 90, 90), 1, cv2.LINE_AA)  # fmt: skip
        cv2.imwrite(str(a.runs / f"{pid}-compare.jpg"), np.vstack([bar, strip])[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 90])  # fmt: skip
    offsets = np.array([v["offset_stops"] for v in report["photos"].values()])
    # a parametric response, log Y = log 0.18 + gamma (log E - log E18), least squares on the
    # blocks below the shoulder (Y < 0.85)
    sel = all_y < 0.85
    gamma, intercept = np.polyfit(np.log(all_e[sel]), np.log(all_y[sel]), 1)
    e18 = float(np.exp((np.log(0.18) - intercept) / gamma))
    # scenes: photos of one place and view (their poses within 30 deg of azimuth and 10 of
    # depression); each scene left out in turn, its photos' offsets from a fit to the others
    scenes = []
    for pid in report["photos"]:
        az, dep = poses[pid]["pose_deg"][:2]
        for sc in scenes:
            az0, dep0 = poses[sc[0]]["pose_deg"][:2]
            if abs((az - az0 + 180) % 360 - 180) < 30 and abs(dep - dep0) < 10:
                sc.append(pid)
                break
        else:
            scenes.append([pid])
    held_out = {}
    for sc in scenes:
        rest = [k for k in report["photos"] if k not in sc]
        if not rest:
            continue
        e_r = np.concatenate([data[k][0] for k in rest])
        y_r = np.concatenate([data[k][1] for k in rest])
        ok = y_r < 0.85
        g_r, i_r = np.polyfit(np.log(e_r[ok]), np.log(y_r[ok]), 1)
        for k in sc:
            e_k, y_k = data[k][0], data[k][1]
            res_k = np.log2(y_k) - (g_r * np.log(e_k) + i_r) / np.log(2)
            held_out[k] = round(float(np.median(res_k)), 3)
    lo = np.array(list(held_out.values()))
    report["summary"] = {
        "photos": len(report["photos"]), "scenes": [sc for sc in scenes],
        "offset_spread_stops_sd": round(float(offsets.std()), 3),
        "offset_range_stops": [round(float(offsets.min()), 3), round(float(offsets.max()), 3)],
        "held_out_scene_offsets_stops": held_out,
        "held_out_spread_stops_sd": round(float(lo.std()), 3) if len(lo) else None,
        "exposure_range_stops": round(float(np.log2(max(v["settings"]["S"] * v["settings"]["t"]
                                                       / v["settings"]["N"] ** 2
                                                       for v in report["photos"].values())
                                                   / min(v["settings"]["S"] * v["settings"]["t"]
                                                         / v["settings"]["N"] ** 2
                                                         for v in report["photos"].values()))), 2),
        "sea_minus_land_stops": {k: v["sea_minus_land_stops"]
                                 for k, v in report["photos"].items()
                                 if v["sea_minus_land_stops"] is not None},
        "land_fit_gamma": round(float(g_land), 3),
        "rendered_luminance_range_stops": round(float(np.log2(
            np.percentile(all_e, 95) / np.percentile(all_e, 5))), 2),
        "fit_e18": round(e18, 2), "fit_gamma": round(float(gamma), 3),
        "iso12232_exposure_for_18pct_grey": round(ISO_GREY_EXPOSURE, 2),
        "fit_vs_iso_stops": round(float(np.log2(e18 / ISO_GREY_EXPOSURE)), 3),
        "data_e_p1_p99": np.percentile(all_e, [1, 99]).round(1).tolist(),
        "data_y_p1_p99": np.percentile(all_y, [1, 99]).round(3).tolist(),
        "curve_log_e": centres.round(4).tolist(),
        "curve_log_y": values.round(4).tolist(),
    }  # fmt: skip
    (a.runs / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=1))
    for pid, v in report["photos"].items():
        print(pid, v)
    # the curve, every block of every photo, and the ISO 12232 line
    try:
        import matplotlib
    except ImportError:
        print("no matplotlib: curve.png not drawn")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for e, y, *_ in data.values():
        ax[0].scatter(e, y, s=2, alpha=0.25)
    xs = np.exp(np.linspace(centres[0] - 1, centres[-1] + 0.3, 200))
    ax[0].plot(xs, curve(xs), "k", lw=2, label="curva de camara ajustada (todas las fotos)")
    ax[0].plot(xs, np.clip(0.18 * xs / ISO_GREY_EXPOSURE, 0, 1), "k--", lw=1,
               label="ISO 12232 (18 % en E = 10/q), lineal")  # fmt: skip
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("exposicion predicha por el render, E = L t S / N^2  (cd m^-2 s)")
    ax[0].set_ylabel("luminancia de la foto (sRGB decodificado)")
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].grid(alpha=0.25, which="both")
    ids = list(report["photos"])
    off = [report["photos"][i]["offset_stops"] for i in ids]
    lab = [i[-6:] + "  f/" + f"{report['photos'][i]['settings']['N']:g}" + " ISO"
           + f"{report['photos'][i]['settings']['S']:g}" for i in ids]  # fmt: skip
    ax[1].bar(range(len(ids)), off, color="#4c78a8")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(range(len(ids)))
    ax[1].set_xticklabels(lab, fontsize=6, rotation=90)
    ax[1].set_ylabel("desfase de cada foto respecto a la curva comun (pasos)")
    ax[1].set_title(f"desviacion tipica {offsets.std():.2f} pasos", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.runs / "curve.png", dpi=130)


if __name__ == "__main__":
    main()
