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
            LocalMappingBA = 1,
            LoopClosingBA = 2,
            ScaleRefinement = 3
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
            mvAssociatedKeyFrames.reserve(nKFs);
        }

        void addKeyFrame(dso::FrameHessian* pKF, Sophus::SE3d firstFrame)
        {
            std::unique_lock<std::mutex> lock(mMutexKeyFrames);
            std::vector<float> pixels;
            std::vector<float> pointsLocal;
            pKF->GetKeypointInfo(pixels, pointsLocal, Hcalib, firstFrame);

            mvAssociatedKeyFrames.emplace_back(
                std::make_tuple(
                    pKF->frameID,
                    0,
                    pKF->shell->camToWorld.inverse(),
                    pKF->dI_c,
                    false,
                    nullptr,
                    pixels,
                    pointsLocal,
                    pKF->shell->image_name
                    )
                    );
        }

        std::vector<std::tuple<
            unsigned long,
            unsigned long,
            Sophus::SE3d,
            Eigen::Vector3f*,
            bool,
            Eigen::Vector3f*,
            std::vector<float>,
            std::vector<float>,
            std::string
            >>&
        associatedKeyFrames() { return mvAssociatedKeyFrames; }

        void reserveMapPoints(const std::size_t nMPs)
        {
            int length = nMPs * 3;
            std::get<0>(mvAssociatedMapPoints).reserve(length);
            std::get<1>(mvAssociatedMapPoints).reserve(length);
        }

        void addMapPoint(dso::Point* p, Sophus::SE3d fPcamToWorld)
        {
            std::unique_lock<std::mutex> lock(mMutexMapPoints);
            Eigen::Vector3d pt = p->getWorldPosition(1 / Hcalib->fxl(), 1 / Hcalib->fyl(), 
								-Hcalib->cxl() / Hcalib->fxl(), -Hcalib->cyl() / Hcalib->fyl(), 
								fPcamToWorld);
            std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[0]));
            std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[1]));
            std::get<0>(mvAssociatedMapPoints).emplace_back(static_cast<float>(pt[2]));

            Eigen::Vector3f color = p->getColourRGB();
            std::get<1>(mvAssociatedMapPoints).emplace_back(color[0]);
            std::get<1>(mvAssociatedMapPoints).emplace_back(color[1]);
            std::get<1>(mvAssociatedMapPoints).emplace_back(color[2]);
        }

        std::tuple<std::vector<float/*pos*/>, std::vector<float/*color*/>>&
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
                std::vector<float/*color*/>> mvAssociatedMapPoints;

        std::vector<std::tuple<
            unsigned long /*Id*/,
            unsigned long/*CameraId*/,
            Sophus::SE3d/*pose*/,
            Eigen::Vector3f* /*image*/,
            bool/*isLoopClosure*/,
            Eigen::Vector3f* /*auxiliaryImage*/,
            std::vector<float>/*keypoints pixel*/,
            std::vector<float>/*keypoints local 3D*/,
            std::string/*main image file name*/
            >> mvAssociatedKeyFrames;

        // Mutex
        mutable std::mutex mMutexMapPoints;
        mutable std::mutex mMutexKeyFrames;

        dso::CalibHessian* Hcalib;
    };
}