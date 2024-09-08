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



#include "map_drawer.h"



ImGuiMapDrawer::ImGuiMapDrawer()
{
    newParameterLoader();
}

void ImGuiMapDrawer::newParameterLoader() {
    mKeyFrameSize = 0.1f;
    mKeyFrameLineWidth = 1.0f;
    mGraphLineWidth = 1.0f;
    mPointSize = 2.0f;
    mCameraSize = 0.15f;
    mCameraLineWidth  = 2.0f;
}

void ImGuiMapDrawer::SetCurrentCameraTwc(const Sophus::SE3f &Twc)
{
    std::unique_lock<std::mutex> lock(mMutexCamera);
    mCameraPose = Twc;
}

void ImGuiMapDrawer::SetInitCameraTwc(const Sophus::SE3f &Twc)
{
    std::unique_lock<std::mutex> lock(mMutexCamera);
    mInitCameraPose = Twc;
}

void ImGuiMapDrawer::GetOpenGLCameraMatrix(const bool get_current, Sophus::SE3f &Tcw, glm::mat4 &glmTwc, glm::mat4 &MOw)
{
    Eigen::Matrix4f Twc;
    {
        std::unique_lock<std::mutex> lock(mMutexCamera);
        if (get_current)
        {
            Twc = mCameraPose.matrix();
            Tcw = mCameraPose.inverse();
        }
        else
        {
            Twc = mInitCameraPose.matrix();
            Tcw = mInitCameraPose.inverse();
        }
    }
    glmTwc = trans4x4Eigen2glm(Twc);

    MOw = glm::mat4(1.0f);
    MOw[3][0] = Twc(0, 3);
    MOw[3][1] = Twc(1, 3);
    MOw[3][2] = Twc(2, 3);
}
