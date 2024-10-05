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

	Vec3f centerProjectedTo;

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


class ImmaturePoint : public Point
{
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

	int wG0;
	int hG0;

	Mat22f gradH;
	Vec2f gradH_ev;
	Mat22f gradH_eig;
	float energyTH;
	FrameHessian* host;
	int idxInImmaturePoints;

	float quality;

	float my_type;

	float idepth_min;
	float idepth_max;
	static float avg_idepth;
	static unsigned int num_idepth;
	ImmaturePoint(int u_, int v_, Global_Calib& globalCalib_, FrameHessian* host_, float type, CalibHessian* HCalib, GlobalSettings& globalSettings_);
	~ImmaturePoint();

	ImmaturePointStatus traceOn(FrameHessian* frame, const Mat33f &hostToFrame_KRKi, const Vec3f &hostToFrame_Kt, const Vec2f &hostToFrame_affine, CalibHessian* HCalib, bool debugPrint=false);

	ImmaturePointStatus lastTraceStatus;
	Vec2f lastTraceUV;
	float lastTracePixelInterval;

	float idepth_GT;

	Eigen::Vector3d getWorldPosition(float fxi, float fyi, float cxi, float cyi, SE3 camToWorld) override
	{
		Eigen::Vector3d worldPoint = convert_uv_xyz(u, v, (idepth_min+idepth_max)/2.0f,
								fxi, fyi, cxi, cyi, camToWorld);

		return worldPoint;
	}
private:
	GlobalSettings& globalSettings;
	Global_Calib& globalCalib;

};


class ImmaturePointTemporaryHessian
{
public:
	std::vector<ImmaturePointResidual> residuals;

	float lastEnergy;
	float lastHdd;
	float lastbd;
	float currentIdepth;

	int numGoodRes;

	explicit ImmaturePointTemporaryHessian(int num_res){
		lastEnergy = 0;
		lastHdd = 0;
		lastbd = 0;
		currentIdepth = 0;

		numGoodRes = 0;

		residuals.reserve(num_res);

	}

	ImmaturePointTemporaryHessian(const ImmaturePointTemporaryHessian& t) = delete;

	ImmaturePointTemporaryHessian& operator=(const ImmaturePointTemporaryHessian& t) = delete;

	void release(){
		lastEnergy = 0;
		lastHdd = 0;
		lastbd = 0;
		currentIdepth = 0;

		numGoodRes = 0;

		residuals.clear();
	};
	inline ~ImmaturePointTemporaryHessian() {release();}
};

class ImmaturePointHessian: public ImmaturePointTemporaryHessian, public Point{
	public:
		enum imStatus {ACTIVE=0, INACTIVE, OUTLIER, OOB, MARGINALIZED};
		imStatus status;

		std::pair<ImmaturePointResidual*, ResState> imlastResiduals[2]; 	// contains information about residuals to the last two (!) frames. ([0] = latest, [1] = the one before).

		static int instanceCounter;

		int wG0;
		int hG0;

		float maxRelBaseline;

		FrameHessian* host;
	
		explicit ImmaturePointHessian(const ImmaturePoint* rawpoint, const ImmaturePointTemporaryHessian* tr, int num_res): 
			ImmaturePointTemporaryHessian{num_res}, status{imStatus::INACTIVE}, Point()
		{
			instanceCounter++;

			lastEnergy = tr->lastEnergy;
			lastHdd = tr->lastHdd;
			lastbd = tr->lastbd;
			currentIdepth = tr->currentIdepth;
			mbRetrived = rawpoint->mbRetrived;

			numGoodRes = tr->numGoodRes;
			
			for(unsigned int i = 0; i < tr->residuals.size(); i++){
				if(tr->residuals[i].state_state == ResState::IN)
					residuals.push_back(tr->residuals[i]);
			}
			
			wG0 = rawpoint->wG0;
			hG0 = rawpoint->hG0;

			u = rawpoint->u;
			v = rawpoint->v;
			hostFrameID = rawpoint->hostFrameID;

			host = rawpoint->host;

			maxRelBaseline = 0;

			std::copy(std::begin(rawpoint->color), std::end(rawpoint->color), std::begin(color));
			std::copy(std::begin(rawpoint->weights), std::end(rawpoint->weights), std::begin(weights));
		
			if(rawpoint->colourValid){
				colourValid = true;
			}else{
				colourValid = false;
			}
			
			for(int i = 0; i < PATTERNNUM; i++){
				colour3[i] = rawpoint->colour3[i];
			}
		}

		inline ~ImmaturePointHessian(){
			instanceCounter--;
		}

		inline bool isOOB(const std::vector<FrameHessian*>& toKeep, const std::vector<FrameHessian*>& toMarg,
			float setting_minGoodActiveResForMarg) const
		{
			int visInToMarg = 0;
			for(ImmaturePointResidual r : residuals)
			{
				if(r.state_state != ResState::IN) continue;
				for(const FrameHessian* k : toMarg) if(r.target == k) visInToMarg++;
			}
			if((int)residuals.size() >= setting_minGoodActiveResForMarg &&
					(int)residuals.size()-visInToMarg < setting_minGoodActiveResForMarg)
				return true;

			if(imlastResiduals[0].second == ResState::OOB) return true;
			if(residuals.size() < 2) return false;
			if(imlastResiduals[0].second == ResState::OUTLIER && imlastResiduals[1].second == ResState::OUTLIER) return true;
			return false;
		}

		inline bool isInlierNew(float setting_minGoodActiveResForMarg, float setting_minGoodResForMarg)
		{
			return (int)residuals.size() >= setting_minGoodActiveResForMarg
						&& numGoodRes >= setting_minGoodResForMarg;
		}

		Eigen::Vector3d getWorldPosition(float fxi, float fyi, float cxi, float cyi, SE3 camToWorld) override
		{
			Eigen::Vector3d worldPoint = convert_uv_xyz(u, v, currentIdepth,
									fxi, fyi, cxi, cyi, camToWorld);

			return worldPoint;
		}
};


}

