import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.nn import functional as F
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("FCGF inference uses the optional PyTorch dependency") from error

from shomei.fcgf_frozen import (
    CHECKPOINT,
    FrozenFCGF,
    kernel_matches,
    sparse_convolution,
    tensor_map,
    voxelize,
)


class FrozenFCGFTests(unittest.TestCase):
    def test_first_point_per_voxel_on_either_side_of_zero(self):
        points = np.array([[0.049, 0, 0], [-0.001, 0, 0], [0.02, 0, 0], [-0.05, 0, 0],
                           [0.05, 0, 0], [-0.051, 0, 0], [0, 0, 0], [0, 0, -0.05]])
        xyz, coords = voxelize(points)
        np.testing.assert_array_equal(xyz, points[[0, 1, 4, 5, 7]])
        np.testing.assert_array_equal(coords, [[0, 0, 0], [-1, 0, 0], [1, 0, 0], [-2, 0, 0], [0, 0, -1]])

    def test_sparse_forward_and_transpose_match_dense_convolution(self):
        inputs = np.array([[1, -2, -1], [-2, 0, 2], [-1, 1, -1], [2, -1, 0], [0, 1, 0], [2, 2, -2]])
        outputs = np.unique((inputs // 2) * 2, axis=0)
        kernel = torch.arange(27 * 2 * 3, dtype=torch.float64).reshape(27, 2, 3) / 23
        features = torch.arange(1, 13, dtype=torch.float64).reshape(6, 2)
        matches = tensor_map(kernel_matches(inputs, outputs, 3, 1), "cpu")
        dense_input = torch.zeros((1, 2, 5, 5, 5), dtype=torch.float64)
        for (x, y, z), values in zip(inputs + 2, features):
            dense_input[0, :, z, y, x] = values
        # PyTorch dense kernels use (z, y, x), with x contiguous.
        dense_kernel = kernel.reshape(3, 3, 3, 2, 3).permute(4, 3, 0, 1, 2)
        dense_output = F.conv3d(dense_input, dense_kernel, stride=2, padding=1)
        output_indices = (outputs + 2) // 2
        expected = torch.stack([dense_output[0, :, z, y, x] for x, y, z in output_indices])
        sparse_output = sparse_convolution(features, kernel, matches, len(outputs))
        torch.testing.assert_close(sparse_output, expected)

        masked_output = torch.zeros_like(dense_output)
        for (x, y, z), values in zip(output_indices, sparse_output):
            masked_output[0, :, z, y, x] = values
        dense_transpose = F.conv_transpose3d(masked_output, dense_kernel, stride=2, padding=1)
        expected = torch.stack([dense_transpose[0, :, z, y, x] for x, y, z in inputs + 2])
        transpose = [(target, source) for source, target in matches]
        sparse_transpose = sparse_convolution(sparse_output, kernel.transpose(1, 2), transpose, len(inputs))
        torch.testing.assert_close(sparse_transpose, expected)

    def test_official_checkpoint_reproduces_archived_redkitchen(self):
        checkpoint = Path(".cache/fcgf") / CHECKPOINT
        archived = Path("data/sc2-pcr-fcgf-members/7-scenes-redkitchen_cloud_bin_0_fcgf.npz")
        if not checkpoint.is_file() or not archived.is_file():
            self.skipTest("Official checkpoint and archived RedKitchen fragment are optional local data")
        with np.load(archived, allow_pickle=False) as data:
            points, features = FrozenFCGF(checkpoint, "cpu").extract(data["points"])
            np.testing.assert_array_equal(points, data["xyz"])
            np.testing.assert_allclose(features, data["feature"], atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
