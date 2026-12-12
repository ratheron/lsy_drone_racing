# PyInstaller spec of the standalone game, with Python and all packages in one folder. Build with
#     $ pyinstaller scripts/game.spec
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

# Warp reads the source of its kernels at import, also of those in MuJoCo's MJX, so these packages
# need their .py files next to the bytecode
WARP_SOURCES = {"warp": "pyz+py", "mujoco.mjx": "pyz+py"}
WARP_EXTRAS = ["tests/**", "examples/**"]

a = Analysis(
    ["game.py"],
    datas=collect_data_files("lsy_drone_racing")
    + collect_data_files("crazyflow")
    + collect_data_files("warp", excludes=WARP_EXTRAS),
    binaries=collect_dynamic_libs("warp") + collect_dynamic_libs("glfw"),
    # array_api_compat imports its numpy submodules only when the env first uses them
    hiddenimports=collect_submodules("array_api_compat.numpy"),
    excludes=["warp.tests", "warp.examples"],
    module_collection_mode=WARP_SOURCES,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="DroneRacing")
coll = COLLECT(exe, a.binaries, a.datas, name="DroneRacing")
