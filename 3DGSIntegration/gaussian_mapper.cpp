/**
 * This file is part of Photo-SLAM
 *
 * Copyright (C) 2023-2024 Longwei Li and Hui Cheng, Sun Yat-sen University.
 * Copyright (C) 2023-2024 Huajian Huang and Sai-Kit Yeung, Hong Kong University of Science and Technology.
 *
 * Photo-SLAM is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * Photo-SLAM is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
 * the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with Photo-SLAM.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#include "3DGSIntegration/gaussian_mapper.h"

#include "FullSystem/HessianBlocks.h"
#include "util/globalCalib.h"


GaussianMapper::GaussianMapper(
    std::shared_ptr<dso::FullSystem> pSLAM,
    dso::Global_Calib& globalCalib_,
    std::filesystem::path gaussian_config_file_path,
    std::filesystem::path result_dir,
    int seed,
    torch::DeviceType device_type):
        pSLAM_(pSLAM),
        globalCalib(globalCalib_),
        initial_mapped_(false),
        interrupt_training_(false),
        stopped_(false),
        iteration_(0),
        ema_loss_for_log_(0.0f),
        SLAM_ended_(false),
        loop_closure_iteration_(false),
        min_num_initial_map_kfs_(15UL),
        large_rot_th_(1e-1f),
        large_trans_th_(1e-2f),
        training_report_interval_(0)
{
    // Random seed
    std::srand(seed);
    torch::manual_seed(seed);

    // Device
    if (device_type == torch::kCUDA && torch::cuda::is_available()) {
        std::cout << "[Gaussian Mapper]CUDA available! Training on GPU." << std::endl;
        device_type_ = torch::kCUDA;
        model_params_.data_device_ = "cuda";
    }
    else {
        std::cout << "[Gaussian Mapper]Training on CPU." << std::endl;
        device_type_ = torch::kCPU;
        model_params_.data_device_ = "cpu";
    }

    result_dir_ = result_dir;
    CHECK_DIRECTORY_AND_CREATE_IF_NOT_EXISTS(result_dir)
    config_file_path_ = gaussian_config_file_path;
    readConfigFromFile(gaussian_config_file_path);

    std::vector<float> bg_color;
    if (model_params_.white_background_)
        bg_color = {1.0f, 1.0f, 1.0f};
    else
        bg_color = {0.0f, 0.0f, 0.0f};
    background_ = torch::tensor(bg_color,
                    torch::TensorOptions().dtype(torch::kFloat32).device(device_type_));
    
    override_color_ = torch::empty(0, torch::TensorOptions().device(device_type_));

    // Initialize scene and model
    gaussians_ = std::make_shared<GaussianModel>(model_params_);
    scene_ = std::make_shared<GaussianScene>(model_params_);

    // Mode
    if (!pSLAM) {
        return;
    }

    // Sensors
    this->sensor_type_ = MONOCULAR;

    // Cameras
    cv::Size SLAM_im_size = cv::Size(globalCalib.wG[0], globalCalib.hG[0]);
    UndistortParams undistort_params(
        SLAM_im_size
    );

    dso::CalibHessian* calib = pSLAM->getCalibPtr();

    Camera camera;
    camera.camera_id_ = 0;

    camera.setModelId(Camera::CameraModelType::PINHOLE);
    float SLAM_fx = calib->fxl();
    float SLAM_fy = calib->fyl();
    float SLAM_cx = calib->cxl();
    float SLAM_cy = calib->cyl();

    // Old K, i.e. K in SLAM
    cv::Mat K = (
        cv::Mat_<float>(3, 3)
            << SLAM_fx, 0.f, SLAM_cx,
                0.f, SLAM_fy, SLAM_cy,
                0.f, 0.f, 1.f
    );

    camera.width_ = undistort_params.old_size_.width;
    float x_ratio = static_cast<float>(camera.width_) / undistort_params.old_size_.width;

    camera.height_ = undistort_params.old_size_.height;
    float y_ratio = static_cast<float>(camera.height_) / undistort_params.old_size_.height;

    camera.num_gaus_pyramid_sub_levels_ = num_gaus_pyramid_sub_levels_;
    camera.gaus_pyramid_width_.resize(num_gaus_pyramid_sub_levels_);
    camera.gaus_pyramid_height_.resize(num_gaus_pyramid_sub_levels_);
    for (int l = 0; l < num_gaus_pyramid_sub_levels_; ++l) {
        camera.gaus_pyramid_width_[l] = camera.width_ * this->kf_gaus_pyramid_factors_[l];
        camera.gaus_pyramid_height_[l] = camera.height_ * this->kf_gaus_pyramid_factors_[l];
    }

    camera.params_[0]/*new fx*/= SLAM_fx * x_ratio;
    camera.params_[1]/*new fy*/= SLAM_fy * y_ratio;
    camera.params_[2]/*new cx*/= SLAM_cx * x_ratio;
    camera.params_[3]/*new cy*/= SLAM_cy * y_ratio;

    cv::Mat K_new = (
        cv::Mat_<float>(3, 3)
            << camera.params_[0], 0.f, camera.params_[2],
                0.f, camera.params_[1], camera.params_[3],
                0.f, 0.f, 1.f
    );

    // Undistortion
    if (this->sensor_type_ == MONOCULAR)
        undistort_params.dist_coeff_.copyTo(camera.dist_coeff_);

    camera.initUndistortRectifyMapAndMask(K, SLAM_im_size, K_new, true);

    undistort_mask_[camera.camera_id_] =
        tensor_utils::cvMat2TorchTensor_Float32(
            camera.undistort_mask, device_type_);

    cv::Mat viewer_sub_undistort_mask;
    int viewer_image_height_ = camera.height_ * rendered_image_viewer_scale_;
    int viewer_image_width_ = camera.width_ * rendered_image_viewer_scale_;
    cv::resize(camera.undistort_mask, viewer_sub_undistort_mask,
                cv::Size(viewer_image_width_, viewer_image_height_));
    viewer_sub_undistort_mask_[camera.camera_id_] =
        tensor_utils::cvMat2TorchTensor_Float32(
            viewer_sub_undistort_mask, device_type_);

    cv::Mat viewer_main_undistort_mask;
    int viewer_image_height_main_ = camera.height_ * rendered_image_viewer_scale_main_;
    int viewer_image_width_main_ = camera.width_ * rendered_image_viewer_scale_main_;
    cv::resize(camera.undistort_mask, viewer_main_undistort_mask,
                cv::Size(viewer_image_width_main_, viewer_image_height_main_));
    viewer_main_undistort_mask_[camera.camera_id_] =
        tensor_utils::cvMat2TorchTensor_Float32(
            viewer_main_undistort_mask, device_type_);

    if (!viewer_camera_id_set_) {
        viewer_camera_id_ = camera.camera_id_;
        viewer_camera_id_set_ = true;
    }
    this->scene_->addCamera(camera);
}


cv::Mat GaussianMapper::renderFromPose(
    const Sophus::SE3f &Tcw,
    const int width,
    const int height,
    const bool main_vision)
{
    if (!initial_mapped_ || getIteration() <= 0)
        return cv::Mat(height, width, CV_32FC3, cv::Vec3f(0.0f, 0.0f, 0.0f));
    std::shared_ptr<GaussianKeyframe> pkf = std::make_shared<GaussianKeyframe>();
    pkf->zfar_ = z_far_;
    pkf->znear_ = z_near_;
    // Pose
    pkf->setPose(
        Tcw.unit_quaternion().cast<double>(),
        Tcw.translation().cast<double>());
    try {
        // Camera
        Camera& camera = scene_->cameras_.at(viewer_camera_id_);
        pkf->setCameraParams(camera);
        // Transformations
        pkf->computeTransformTensors();
    }
    catch (std::out_of_range) {
        throw std::runtime_error("[GaussianMapper::renderFromPose]KeyFrame Camera not found!");
    }

    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> render_pkg;
    {
        std::unique_lock<std::mutex> lock_render(mutex_render_);
        // Render
        render_pkg = GaussianRenderer::render(
            pkf,
            height,
            width,
            gaussians_,
            pipe_params_,
            background_,
            override_color_
        );
    }

    // Result
    torch::Tensor masked_image;
    if (main_vision)
        masked_image = std::get<0>(render_pkg) * viewer_main_undistort_mask_[pkf->camera_id_];
    else
        masked_image = std::get<0>(render_pkg) * viewer_sub_undistort_mask_[pkf->camera_id_];
    return tensor_utils::torchTensor2CvMat_Float32(masked_image);
}

