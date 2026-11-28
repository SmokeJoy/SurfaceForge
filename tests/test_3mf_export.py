"""3MF export and archive integrity tests."""

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import run_optical_conformal
from engine.geometry.wavy_fixture import WavySurfaceSpec, generate_calibration_grayscale_image
from engine.optics.beer_lambert import Filament


def test_multimaterial_3mf_export_and_reload(tmp_path):
    spec = WavySurfaceSpec(width_mm=50.0, height_mm=50.0, nx=32, ny=32)
    img = generate_calibration_grayscale_image(size=64)
    black = Filament(name="Black", rgb=(24, 24, 26), td_mm=0.35)
    white = Filament(name="White", rgb=(242, 240, 234), td_mm=2.20)

    res = run_optical_conformal(spec, img, black, white)
    parts = [
        ("Black_Substrate", res.meshes["Black_Substrate"], MaterialSpec("PLA Black", black.rgb, extruder=1)),
        ("White_Translucent", res.meshes["White_Translucent"], MaterialSpec("PLA White", white.rgb, extruder=2)),
    ]
    out_file = tmp_path / "test_conformal.3mf"
    export_multimaterial_3mf(parts, out_file)

    val = validate_3mf_archive(out_file)
    assert val["unit"] == "millimeter"
    assert val["xml_mesh_objects"] == 2
    assert val["reloaded_geometries"] == 2
    for gname, gstat in val["geometries"].items():
        assert gstat["is_watertight"], f"Reloaded {gname} not watertight"
        assert gstat["volume_mm3"] > 0.0
