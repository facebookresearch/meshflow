import torch

from meshflow.utils.mesh import Mesh


def test_build_topology_pads_mesh_with_fewer_vertices_than_target():
    # A tetrahedron exercises the padding path while keeping the geometry
    # non-degenerate and independent of external fixture files.
    verts = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor(
        [
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
        ],
        dtype=torch.long,
    )

    topology = Mesh(verts, faces).build_topology(
        topology_feats_type=[
            "verts_normal",
            "neighbor_points",
            "degree",
            "adjacency_matrix",
        ],
        n_verts=32,
        max_degree=8,
    )

    assert topology["num_verts"] == 4
    assert topology["padded_verts"].shape == (32, 3)
    assert topology["verts_mask"].shape == (32, 1)
    assert topology["verts_mask"][:4].all()
    assert not topology["verts_mask"][4:].any()
    assert topology["verts_normal"].shape == (32, 3)
    assert topology["neighbor_points"].shape == (32, 8 * 3)
    assert topology["degree"].shape == (32, 1)
    assert topology["adjacency_matrix"].shape == (32, 32)
