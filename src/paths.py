"""Where things are, and the local origin. Local x = NZTM E - OX, y = NZTM N - OY, z = NZVD2016 height, true metres."""
import pathlib
ROOT = pathlib.Path(__file__).parents[1]; OUT = ROOT / 'out2'; DATA = pathlib.Path('C:/Data/spaghetti-nz-2')        # the version with the Harbour Bridge; the published alpha was built from out/ and C:/Data/spaghetti-nz
OX, OY = 1756800.0, 5919400.0                      # about the middle of the junction, by Newton Road
ID, NAME = 'spaghetti_nz', 'Spaghetti Junction'    # EVO track ids: 16 characters at most
OUT.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True, parents=True)
