/**
* This file is part of GSO, written by  Yan Song Hu.
*
* Copyright 2024 Yan Song Hu
*
* GSO is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* GSO is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with GSO. If not, see <http://www.gnu.org/licenses/>.
*/



#pragma once

#include "Eigen/Core"
#include "sophus/sim3.hpp"
#include "sophus/se3.hpp"

#include "dso/FullSystem/HessianBlocks.h"
#include "dso/util/settings.h"

#include <set>
#include <vector>
#include <unordered_set>
#include <queue>
#include <mutex>
#include <tuple>

namespace GS
{
    class MappingOperation
    {
    public:
        enum OprType{
            LocalMappingBA = 1
        };

    private:
        MappingOperation(
            const MappingOperation &opr,
            const std::lock_guard<std::mutex> &,
            const std::lock_guard<std::mutex> &)
            : mvAssociatedKeyFrames(std::move(opr.mvAssociatedKeyFrames)),
            mvAssociatedMapPoints(std::move(opr.mvAssociatedMapPoints)),
            meOperationType(opr.meOperationType),
            mfScale(opr.mfScale),
            mT(opr.mT)
        {}

    public:
        MappingOperation(
            dso::CalibHessian* globalCalib,
            OprType type,
            const float scale = 1.0f,
            const Sophus::SE3d T = Sophus::SE3d(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()),
            const std::size_t nKFs = 0UL,
            const std::size_t nMPs = 0UL)
            : meOperationType(type),
            mfScale(scale),
            mT(T),
            Hcalib(globalCalib)
        {
            mvAssociatedKeyFrames.reserve(nKFs);
            int length = nMPs * 3;
            std::get<0>(mvAssociatedMapPoints).reserve(length);
            std::get<1>(mvAssociatedMapPoints).reserve(length);
        }

        MappingOperation(const MappingOperation &opr)
            : MappingOperation(
                opr,
                std::lock_guard<std::mutex>(opr.mMutexKeyFrames),
                std::lock_guard<std::mutex>(opr.mMutexMapPoints))
        {}

    public:
        void reserveKeyFrames(const std::size_t nKFs)
        {
            if(nKFs>0) mvAssociatedKeyFrames.reserve(nKFs);
        }

        void addKeyFrame(dso::FrameHessian* pKF, Sophus::SE3d firstFrame)
        {
            std::unique_lock<std::mutex> lock(mMutexKeyFrames);
            
            mvAssociatedKeyFrames.emplace_back(
                std::make_tuple(
                    pKF->frameID,
                    0,
                    (pKF->shell->camToWorld).inverse(),
                    pKF->dI_c.clone(),
                    pKF->shell->image_name
                    )
                    );
        }

        std::vector<std::tuple<
            unsigned long,
            unsigned long,
            Sophus::SE3d,
            cv::Mat,
            std::string
            >>&
        associatedKeyFrames() { return mvAssociatedKeyFrames; }

        void reserveMapPoints(const std::size_t nMPs)
        {
            int length = nMPs * 3;
            if (length > 0){
                std::get<0>(mvAssociatedMapPoints).reserve(length);
                std::get<1>(mvAssociatedMapPoints).reserve(length);
            }
        }

        void addMapPoint(dso::Point* p, Sophus::SE3d fPcamToWorld, bool noise = false)
        {
            std::unique_lock<std::mutex> lock(mMutexMapPoints);
            Eigen::Vector3d pt = p->getWorldPosition(1 / Hcalib->fxl(), 1 / Hcalib->fyl(), 
								-Hcalib->cxl() / Hcalib->fxl(), -Hcalib->cyl() / Hcalib->fyl(), 
								fPcamToWorld);
            if (noise){
                std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[0]*(1+float(50-(rand() % 100)) / 5000)));
                std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[1]*(1+float(50-(rand() % 100)) / 5000)));
                std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[2]*(1+float(50-(rand() % 100)) / 5000)));
            } else {
                std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[0]));
                std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[1]));
                std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[2]));

            }
            Eigen::Vector3f color = p->getColourRGBfloat();
            std::get<1>(mvAssociatedMapPoints).emplace_back(color[0]);
            std::get<1>(mvAssociatedMapPoints).emplace_back(color[1]);
            std::get<1>(mvAssociatedMapPoints).emplace_back(color[2]);

            std::get<2>(mvAssociatedMapPoints).emplace_back(p->u);
            std::get<3>(mvAssociatedMapPoints).emplace_back(p->v);
            std::get<4>(mvAssociatedMapPoints).emplace_back(p->hostFrameID);
        }

        std::tuple<std::vector<float/*pos*/>, std::vector<float/*color*/>, 
                std::vector<float/*u*/>, std::vector<float/*v*/>, std::vector<int/*hostFrameID*/>>&
        associatedMapPoints() { return mvAssociatedMapPoints; }

    public:
        // Type
        OprType meOperationType;

        // Data
        float mfScale; ///<  ScaleRefinement: global; LoopClosingBA: only for visible; LocalMappingBA: meaningless
        Sophus::SE3d mT;

    protected:
        // Data
        std::tuple<std::vector<float/*pos*/>,
                std::vector<float/*color*/>,
                std::vector<float/*u*/>,
                std::vector<float/*v*/>,
                std::vector<int/*hostFrameID*/>> mvAssociatedMapPoints;;

        std::vector<std::tuple<
            unsigned long /*Id*/,
            unsigned long/*CameraId*/,
            Sophus::SE3d/*pose*/,
            cv::Mat /*image*/,
            std::string/*main image file name*/
            >> mvAssociatedKeyFrames;

        // Mutex
        mutable std::mutex mMutexMapPoints;
        mutable std::mutex mMutexKeyFrames;

        dso::CalibHessian* Hcalib;
    };
}