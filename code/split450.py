"""Data split for the 450 m x 450 m cities: 18 training and 2 validation directions per city.

Training directions cover the full circle, at mixed distances (0-30 deg) from the
6 directions in each city's lookup database."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get('WIND_SRC', ROOT + '/data/simulations')      # not included, see README.md
CACHE = os.environ.get('WIND_CACHE', ROOT + '/data/cache')
FIRST_FRAME = 8749          # t = 1750 s; earlier frames are flow spin-up


def _ring(base):
    return sorted((base + b + o) % 360 for b in range(0, 360, 60) for o in ((10, 30, 40) if b % 120 == 0 else (0, 20, 50)))


SPLIT = {
    'train_city_1_450': dict(train=_ring(0), val=[100, 210]),
    'train_city_2_450': dict(train=_ring(10), val=[100, 220]),
    'train_city_3_450': dict(train=_ring(20), val=[160, 350]),
}
TEST_ANGLES = [a for a in range(0, 360, 10) if a % 60]          # 30 angles, none in the test database


def npz(city, a, kind='train'):
    return f'{SRC}/{city}/cfd_{kind}_a{a:07.3f}_s2.0_z2000.npz'
