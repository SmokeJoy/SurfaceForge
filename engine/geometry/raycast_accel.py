"""Shared BVH raycaster with bounded batch chunking, memory guards, and coordinate transforms."""

from __future__ import annotations

from collections.abc import Callable
import threading
from typing import Any

import numpy as np
import trimesh

# spatialindex_c-64.dll (rtree) is NOT thread-safe across concurrent Python threads reading or
# building Index handles on Windows; serializing ray queries prevents 0x0 / 0xFFFFFFFFFFFFFFFF AVs
# and heap corruption (0xc0000374).
_RTREE_GLOBAL_LOCK = threading.RLock()


def get_rtree_lock() -> threading.RLock:
    """Return the process-wide reentrant lock guarding non-thread-safe rtree/spatialindex calls."""
    return _RTREE_GLOBAL_LOCK


class RaycastCancelledError(RuntimeError):
    """Raised when cooperative cancellation is requested during chunked raycasting."""


class SharedMeshRaycaster:
    """Thread-safe / reusable BVH raycaster avoiding redundant mesh copies and huge allocations."""

    def __init__(self, mesh: trimesh.Trimesh, *, default_chunk_size: int = 1024) -> None:
        self.mesh = mesh
        self.default_chunk_size = max(64, int(default_chunk_size))
        self._bvh_warmed = False

    def ensure_bvh(self) -> None:
        """Warm the underlying trimesh rtree BVH lazily once."""
        if self._bvh_warmed or len(self.mesh.faces) == 0:
            self._bvh_warmed = True
            return
        # Trigger single-ray BVH construction once under global rtree lock
        with _RTREE_GLOBAL_LOCK:
            _ = self.mesh.ray.intersects_location(
                np.zeros((1, 3), dtype=np.float64),
                np.array([[0.0, 0.0, -1.0]], dtype=np.float64),
                multiple_hits=False,
            )
            self._bvh_warmed = True

    def release_bvh(self) -> None:
        """Release cached trimesh rtree BVH & derived triangle caches; lazily rebuilds on next raycast."""
        with _RTREE_GLOBAL_LOCK:
            try:
                ray_obj = self.mesh.__dict__.get("ray")
                ray_cache = getattr(ray_obj, "_cache", None)
                if ray_cache is not None and hasattr(ray_cache, "clear"):
                    ray_cache.clear()
            except Exception:
                pass
            try:
                cache_obj = getattr(self.mesh, "_cache", None)
                cache_dict = getattr(cache_obj, "cache", None)
                if isinstance(cache_dict, dict):
                    cache_dict.pop("triangles_tree", None)
                    cache_dict.pop("triangles", None)
                    cache_dict.pop("face_normals", None)
                elif cache_obj is not None and hasattr(cache_obj, "clear"):
                    cache_obj.clear()
            except Exception:
                pass
            self._bvh_warmed = False

    @staticmethod
    def transform_rays(
        origins: np.ndarray,
        dirs: np.ndarray,
        matrix_4x4: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform ray origins & unit directions by a 4x4 affine matrix without copying the mesh."""
        m = np.asarray(matrix_4x4, dtype=np.float64)
        rot = m[:3, :3]
        orig_tx = trimesh.transformations.transform_points(np.asarray(origins, dtype=np.float64), m)
        dirs_tx = np.asarray(dirs, dtype=np.float64) @ rot.T
        norms = np.maximum(np.linalg.norm(dirs_tx, axis=1, keepdims=True), 1e-12)
        dirs_tx = dirs_tx / norms
        return orig_tx, dirs_tx

    def intersects_location_chunked(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        *,
        multiple_hits: bool = True,
        chunk_size: int | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        memory_guard: Any | None = None,
        memory_mode: str = "final",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run trimesh.ray.intersects_location in bounded batches to bound peak RAM and support cancel."""
        n_rays = int(len(origins))
        if n_rays == 0 or len(self.mesh.faces) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
            )

        cs = max(64, int(chunk_size or self.default_chunk_size))
        if n_rays <= cs:
            if cancel_cb is not None and cancel_cb():
                raise RaycastCancelledError("Raycast annullato cooperativamente.")
            with _RTREE_GLOBAL_LOCK:
                locs, rids, tids = self.mesh.ray.intersects_location(origins, dirs, multiple_hits=multiple_hits)
                self._bvh_warmed = True
            return (
                np.asarray(locs, dtype=np.float64),
                np.asarray(rids, dtype=np.int64),
                np.asarray(tids, dtype=np.int64),
            )

        all_locs: list[np.ndarray] = []
        all_rids: list[np.ndarray] = []
        all_tids: list[np.ndarray] = []
        for s0 in range(0, n_rays, cs):
            if cancel_cb is not None and cancel_cb():
                raise RaycastCancelledError("Raycast annullato cooperativamente.")
            if memory_guard is not None and ((s0 // cs) % 8 == 0):
                memory_guard.check_memory("raycast_chunk", mode=memory_mode)
            s1 = min(n_rays, s0 + cs)
            with _RTREE_GLOBAL_LOCK:
                locs, rids, tids = self.mesh.ray.intersects_location(
                    origins[s0:s1], dirs[s0:s1], multiple_hits=multiple_hits
                )
                self._bvh_warmed = True
            if len(locs) > 0:
                all_locs.append(np.asarray(locs, dtype=np.float64))
                all_rids.append(np.asarray(rids, dtype=np.int64) + s0)
                all_tids.append(np.asarray(tids, dtype=np.int64))

        if not all_locs:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
            )
        return np.vstack(all_locs), np.concatenate(all_rids), np.concatenate(all_tids)
