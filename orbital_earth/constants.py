"""Constants of the Earth with no dependencies (importable without PyTorch: by frames, and by
the Python of Blender, MuJoCo or Isaac Sim). The WGS84 values are those of NIMA TR8350.2 (2000):
a and GM its defining parameters (Table 3.1), b derived from them (Table 3.3)."""

EARTH_RADIUS = 6378137.0  # m, the WGS84 equatorial radius a
POLAR_RADIUS = 6356752.314245  # m, the WGS84 polar radius b
GM = 3.986004418e14  # m^3/s^2, the Earth's gravitational parameter (WGS84)
