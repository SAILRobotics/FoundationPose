/*
# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
*/


#include "Utils.h"
#include <boost/algorithm/string.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>

namespace py = pybind11;


vectorMatrix4f cluster_poses(float angle_diff, float dist_diff, const vectorMatrix4f &poses_in, const vectorMatrix4f &symmetry_tfs);


vectorMatrix4f array_to_matrix4f_vector(const py::array_t<float, py::array::c_style | py::array::forcecast> &array)
{
  py::buffer_info info = array.request();
  if (info.ndim != 3 || info.shape[1] != 4 || info.shape[2] != 4)
  {
    throw std::runtime_error("Expected an array with shape (N, 4, 4).");
  }

  const float *data = static_cast<const float *>(info.ptr);
  vectorMatrix4f matrices;
  matrices.reserve(info.shape[0]);
  for (ssize_t n = 0; n < info.shape[0]; ++n)
  {
    Eigen::Matrix4f matrix;
    for (ssize_t r = 0; r < 4; ++r)
    {
      for (ssize_t c = 0; c < 4; ++c)
      {
        matrix(r, c) = data[n * 16 + r * 4 + c];
      }
    }
    matrices.push_back(matrix);
  }
  return matrices;
}


py::array_t<float> matrix4f_vector_to_array(const vectorMatrix4f &matrices)
{
  py::array_t<float> array({static_cast<ssize_t>(matrices.size()), static_cast<ssize_t>(4), static_cast<ssize_t>(4)});
  auto out = array.mutable_unchecked<3>();
  for (ssize_t n = 0; n < static_cast<ssize_t>(matrices.size()); ++n)
  {
    for (ssize_t r = 0; r < 4; ++r)
    {
      for (ssize_t c = 0; c < 4; ++c)
      {
        out(n, r, c) = matrices[n](r, c);
      }
    }
  }
  return array;
}


py::array_t<float> cluster_poses_numpy(
  float angle_diff,
  float dist_diff,
  const py::array_t<float, py::array::c_style | py::array::forcecast> &poses_in,
  const py::array_t<float, py::array::c_style | py::array::forcecast> &symmetry_tfs)
{
  vectorMatrix4f poses = array_to_matrix4f_vector(poses_in);
  vectorMatrix4f symmetries = array_to_matrix4f_vector(symmetry_tfs);
  vectorMatrix4f clustered = cluster_poses(angle_diff, dist_diff, poses, symmetries);
  return matrix4f_vector_to_array(clustered);
}



//@angle_diff: unit is degree
//@dist_diff: unit is meter
vectorMatrix4f cluster_poses(float angle_diff, float dist_diff, const vectorMatrix4f &poses_in, const vectorMatrix4f &symmetry_tfs)
{
  printf("num original candidates = %d\n",poses_in.size());
  vectorMatrix4f poses_out;
  poses_out.push_back(poses_in[0]);

  const float radian_thres = angle_diff/180.0*M_PI;

  for (int i=1;i<poses_in.size();i++)
  {
    bool isnew = true;
    Eigen::Matrix4f cur_pose = poses_in[i];
    for (const auto &cluster:poses_out)
    {
      Eigen::Vector3f t0 = cluster.block(0,3,3,1);
      Eigen::Vector3f t1 = cur_pose.block(0,3,3,1);

      if ((t0-t1).norm()>=dist_diff)
      {
        continue;
      }

      for (const auto &tf: symmetry_tfs)
      {
        Eigen::Matrix4f cur_pose_tmp = cur_pose*tf;
        float rot_diff = Utils::rotationGeodesicDistance(cur_pose_tmp.block(0,0,3,3), cluster.block(0,0,3,3));
        if (rot_diff < radian_thres)
        {
          isnew = false;
          break;
        }
      }

      if (!isnew) break;
    }

    if (isnew)
    {
      poses_out.push_back(poses_in[i]);
    }
  }

  printf("num of pose after clustering: %d\n",poses_out.size());
  return poses_out;
}





PYBIND11_MODULE(mycpp, m)
{
  m.def("cluster_poses", &cluster_poses_numpy);
}
