/**
 * This file is part of GSO
 *
 * Copyright (C) 2024-2025 Yan Song Hu, University of Waterloo.
 * 
 * GSO is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * GSO is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
 * the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with Photo-SLAM.
 * If not, see <http://www.gnu.org/licenses/>.
 * 
 * This work is modified from the original work of Photo-SLAM by Longwei Li, Hui Cheng, Huajian Huang, and Sai-Kit Yeung
 * This work is a derivative work of gaussian-splatting by Inria and the Max Planck Institut for Informatik (MPII)
 */



#pragma once

#include "thirdparty/Sophus/sophus/se3.hpp"

#include "drawer_utils.h"

#include "imgui/imgui.h"
#include "imgui/imgui_impl_glfw.h"
#include "imgui/imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <mutex>



class Settings;

class ImGuiMapDrawer
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    ImGuiMapDrawer();

    void newParameterLoader();

    void SetCurrentCameraTwc(const Sophus::SE3f &Twc);
    void GetOpenGLCameraMatrix(const bool get_current, Sophus::SE3f &Tcw, glm::mat4 &glmTwc, glm::mat4 &MOw);

    void SetInitCameraTwc(const Sophus::SE3f &Twc);

    bool mbSetInitCamera = false;

private:

    float mKeyFrameSize;
    float mKeyFrameLineWidth;
    float mGraphLineWidth;
    float mPointSize;
    float mCameraSize;
    float mCameraLineWidth;

    Sophus::SE3f mInitCameraPose;
    Sophus::SE3f mCameraPose;

    std::mutex mMutexCamera;
};
