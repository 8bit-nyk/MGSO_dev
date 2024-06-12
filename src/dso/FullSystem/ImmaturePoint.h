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

#include "util/NumType.h"
#include "FullSystem/HessianBlocks.h"



namespace dso
{

struct ImmaturePointResidual
{
	ResState state_state;
	double state_energy;
	ResState state_NewState;
	double state_NewEnergy;
	FrameHessian* target;
};

enum ImmaturePointStatus {
	IPS_GOOD=0,					// Traced is good
	IPS_SKIPPED=1,				// Good enough to not need tracing, use current values
	IPS_OOB=2,					// Out of Bounds: end tracking & marginalize
	IPS_OUTLIER=3,				// Energy too high, treat as outlier
	IPS_OUTLIER_OUT=4,			// Energy too high, stop optimizing
	IPS_BADCONDITION=5,			// Not traced because bad error bound
	IPS_UNINITIALIZED=6};			// Not even traced once


class ImmaturePoint
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

	int wG0;
	int hG0;

	int databaseID;
	int NNIDs[10];
	bool NNActive;

	// static values
	float color[MAX_RES_PER_POINT];
	float weights[MAX_RES_PER_POINT];

	Eigen::Vector3f colour3[MAX_RES_PER_POINT];
	bool colourValid;

	Mat22f gradH;
	Vec2f gradH_ev;
	Mat22f gradH_eig;
	float energyTH;
	float u,v;
	FrameHessian* host;
	int idxInImmaturePoints;

	float quality;

	float my_type;

	float idepth_min;
	float idepth_max;
	ImmaturePoint(int u_, int v_, int databaseID, int ww, int hh, FrameHessian* host_, float type, CalibHessian* HCalib, GlobalSettings& globalSettings_);
	~ImmaturePoint();

	ImmaturePointStatus traceOn(FrameHessian* frame, const Mat33f &hostToFrame_KRKi, const Vec3f &hostToFrame_Kt, const Vec2f &hostToFrame_affine, CalibHessian* HCalib, bool debugPrint=false);

	ImmaturePointStatus lastTraceStatus;
	Vec2f lastTraceUV;
	float lastTracePixelInterval;

	float idepth_GT;

	void calculateNN();

private:
	GlobalSettings& globalSettings;

};


class ImmaturePointTemporaryHessian
{
public:
	std::vector<ImmaturePointResidual> residuals;

	float lastEnergy;
	float lastHdd;
	float lastbd;
	float currentIdepth;

	int nres;
	int numGoodRes;

	explicit ImmaturePointTemporaryHessian(int num_res){
		lastEnergy = 0;
		lastHdd = 0;
		lastbd = 0;
		currentIdepth = 0;

		nres = 0;
		numGoodRes = 0;

		residuals.reserve(num_res);
	}

	ImmaturePointTemporaryHessian(const ImmaturePointTemporaryHessian& t) = delete;

	ImmaturePointTemporaryHessian& operator=(const ImmaturePointTemporaryHessian& t) = delete;

	~ImmaturePointTemporaryHessian(){}
};

class ImmaturePointHessian: public ImmaturePointTemporaryHessian {
	public:
		enum imPtStatus {ACTIVE=0, INACTIVE, OUTLIER, OOB, MARGINALIZED};
		imPtStatus status;

		int wG0;
		int hG0;

		float huberThreshold;

		float color[MAX_RES_PER_POINT];
		float weights[MAX_RES_PER_POINT];

		int u;
		int v;

		FrameHessian* host;
	
	explicit ImmaturePointHessian(const ImmaturePoint* rawpoint, const ImmaturePointTemporaryHessian* tr,
	float huberThreshold_, int num_res): ImmaturePointTemporaryHessian{num_res},
		huberThreshold{huberThreshold_},status{imPtStatus::INACTIVE}
		{
		lastEnergy = tr->lastEnergy;
		lastHdd = tr->lastHdd;
		lastbd = tr->lastbd;
		currentIdepth = tr->currentIdepth;

		nres = num_res;
		numGoodRes = tr->numGoodRes;
		
		residuals.reserve(tr->residuals.size());
		for(unsigned int i = 0; i < num_res; i++){
			residuals[i] = tr->residuals[i];
		}
		
		wG0 = rawpoint->wG0;
		hG0 = rawpoint->hG0;

		u = rawpoint->u;
		v = rawpoint->v;

		host = rawpoint->host;

		std::copy(std::begin(rawpoint->color), std::end(rawpoint->color), std::begin(color));
		std::copy(std::begin(rawpoint->weights), std::end(rawpoint->weights), std::begin(weights));
	}
};


}

