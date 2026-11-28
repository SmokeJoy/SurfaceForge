"""Regression tests against the independent SurfaceForge_coupon_v0 fixture."""

from pathlib import Path
import numpy as np
import pytest
import trimesh

from engine.export.threemf import validate_3mf_archive

COUPON_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "coupon_v0" / "surfaceforge_coupon"


@pytest.mark.skipif(not COUPON_DIR.is_dir(), reason="SurfaceForge_coupon_v0 fixture not extracted")
def test_coupon_v0_stls_and_3mf_integrity():
    black_stl = trimesh.load(COUPON_DIR / "black_base.stl")
    white_stl = trimesh.load(COUPON_DIR / "white_skin.stl")

    for m in (black_stl, white_stl):
        assert m.is_watertight
        assert m.is_winding_consistent
        assert m.volume > 0.0
        assert np.all(m.area_faces > 1e-10)

    # Exact volume conservation: 48 * 20 * 3.2 = 3072.0 mm3
    assert np.isclose(black_stl.volume + white_stl.volume, 3072.0, atol=1e-3)

    val = validate_3mf_archive(COUPON_DIR / "curved_coupon.3mf")
    assert val["unit"] == "millimeter"
    assert val["xml_mesh_objects"] == 2
    assert val["reloaded_geometries"] == 2
    for gstat in val["geometries"].values():
        assert gstat["is_watertight"]
        assert gstat["volume_mm3"] > 0.0
