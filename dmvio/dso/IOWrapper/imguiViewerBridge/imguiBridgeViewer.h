/**
* This file is part of DSO.
* 
* Copyright 2016 Technical University of Munich and Intel.
* Developed by Jakob Engel <engelj at in dot tum dot de>,
* for more information see <http://vision.in.tum.de/dso>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* DSO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* DSO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with DSO. If not, see <http://www.gnu.org/licenses/>.
*/



#pragma once
#include "boost/thread.hpp"
#include "util/MinimalImage.h"
#include "IOWrapper/Output3DWrapper.h"

#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include "util/settings.h"
#include "util/globalCalib.h"
#include "FullSystem/HessianBlocks.h"
#include "util/FrameShell.h"

namespace dso
{

class FrameHessian;
class CalibHessian;
class FrameShell;


namespace IOWrap
{

/**
 * @brief Publishes basic information to the 3DGS imgui viewer.
 * 
 * Most of the gui handling is done by the 3DGS imgui viewer itself.
 * 
 */
class ImguiBrigeViewer : public Output3DWrapper
{
public:
        bool running;

        cv::Mat liveImage;
        bool haveLiveImage;

        unsigned int w;
        unsigned int h;

        CalibHessian *HCalib;

        Sophus::SE3f camToWorld;

        ImguiBrigeViewer(int w_, int h_, GlobalSettings& globalSettings_) :
        w(w_), h(h_), running(true), HCalib(0)
        {
            liveImage = cv::Mat::zeros(h, w, CV_8UC3);

            haveLiveImage = false;
        }

        ~ImguiBrigeViewer()
        {
        }

        void publishGraph(const std::map<uint64_t, Eigen::Vector2i, std::less<uint64_t>, Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector2i>>> &connectivity) override
        {
        }

        void publishKeyframes( std::vector<FrameHessian*> &frames, bool final, CalibHessian* HCalib) override
        {
        }

        void publishCamPose(FrameShell* frame, CalibHessian* HCalib) override
        {
            this->HCalib = HCalib;

            camToWorld = frame->camToWorld.cast<float>();;
        }


        void pushLiveFrame(FrameHessian* image) override
        {
            image->dI_c.convertTo(liveImage, CV_8UC3, 255);

            haveLiveImage = true;
        }

        void pushPseudoDepth(MinimalImageB3* image) override
        {
            // can be used to get the raw image / intensity pyramid.
        }

        void pushDepthImage(MinimalImageB3* image) override
        {
            // can be used to get the raw image with depth overlay.
        }

        bool needPushDepthImage() override
        {
            return false;
        }

        virtual void pushDepthImageFloat(MinimalImageF* image, FrameHessian* KF ) override
        {
        }

        void join() override
        {
            haveLiveImage = false;
            running = false;
        }

        void reset() override
        {
            liveImage = cv::Mat::zeros(h, w, CV_8UC3);

            haveLiveImage = false;
        }
};
}
}
