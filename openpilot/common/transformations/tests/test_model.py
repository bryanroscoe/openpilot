import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
from openpilot.common.transformations.model import get_warp_matrix, medmodel_frame_from_calib_frame, sbigmodel_frame_from_calib_frame, \
                                                   MAX_MOUNT_OFFSET, MOUNT_HEIGHT_DEFAULT
from openpilot.common.transformations.orientation import rot_from_euler


class TestMountOffset:
  def test_zero_offset_is_unchanged(self):
    intrinsics = DEVICE_CAMERAS[("mici", "os04c10")].narrow_road.intrinsics
    euler = np.array([0.0, 0.05, -0.055])
    np.testing.assert_array_equal(get_warp_matrix(euler, intrinsics), get_warp_matrix(euler, intrinsics, False, 0.0, 1.3))

  def test_road_seen_from_the_centerline(self):
    # a road point as seen by a camera on the car's centerline must sample the pixel where the device,
    # mounted `mount_offset` to the right, really sees it
    height = 1.33
    for dc in (DEVICE_CAMERAS[("mici", "os04c10")], DEVICE_CAMERAS[("tici", "ar0231")]):
      for big, intrinsics, model_from_calib in ((False, dc.narrow_road.intrinsics, medmodel_frame_from_calib_frame),
                                                (True, dc.wide_road.intrinsics, sbigmodel_frame_from_calib_frame)):
        for euler in (np.zeros(3), np.array([0.0, 0.06, -0.056]), np.array([0.01, -0.03, 0.04])):
          camera_from_calib = intrinsics @ view_frame_from_device_frame @ rot_from_euler(euler)
          for mount_offset in (0.2, -0.15):
            warp = get_warp_matrix(euler, intrinsics, big, mount_offset, height)
            for x, y in ((6.0, 0.0), (15.0, -1.8), (40.0, 1.7), (80.0, 0.3)):
              model_px = model_from_calib[:, :3] @ np.array([x, y, height])          # seen from the centerline
              real_px = camera_from_calib @ np.array([x, y - mount_offset, height])  # where the device sees it
              got = warp @ model_px
              np.testing.assert_allclose(got[:2] / got[2], real_px[:2] / real_px[2], atol=1e-6)

  def test_horizon_does_not_move(self):
    # calibration reads the direction of travel from the horizon, so the offset must leave it alone
    intrinsics = DEVICE_CAMERAS[("mici", "os04c10")].narrow_road.intrinsics
    euler = np.array([0.0, 0.06, -0.056])
    for direction in (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.2, 0.0]), np.array([1.0, -0.4, 0.0])):
      model_px = medmodel_frame_from_calib_frame[:, :3] @ direction
      a = get_warp_matrix(euler, intrinsics) @ model_px
      b = get_warp_matrix(euler, intrinsics, False, 0.25, 1.33) @ model_px
      np.testing.assert_allclose(a[:2] / a[2], b[:2] / b[2], atol=1e-6)

  def test_bad_values_cannot_reach_the_model(self):
    intrinsics = DEVICE_CAMERAS[("mici", "os04c10")].narrow_road.intrinsics
    euler = np.array([0.0, 0.06, -0.056])
    plain = get_warp_matrix(euler, intrinsics)

    # not a number: no offset at all
    for offset in (float('nan'), float('inf'), -float('inf')):
      np.testing.assert_array_equal(get_warp_matrix(euler, intrinsics, False, offset, 1.33), plain)

    # too large: limited
    for sign in (1, -1):
      np.testing.assert_array_equal(get_warp_matrix(euler, intrinsics, False, sign * 5.0, 1.33),
                                    get_warp_matrix(euler, intrinsics, False, sign * MAX_MOUNT_OFFSET, 1.33))

    # a height calibration could never give: the starting height is used
    expected = get_warp_matrix(euler, intrinsics, False, 0.15, MOUNT_HEIGHT_DEFAULT)
    for height in (0.0, -1.0, 0.5, 4.0, float('nan'), float('inf')):
      got = get_warp_matrix(euler, intrinsics, False, 0.15, height)
      assert np.isfinite(got).all()
      np.testing.assert_array_equal(got, expected)
    assert not np.array_equal(expected, plain)
