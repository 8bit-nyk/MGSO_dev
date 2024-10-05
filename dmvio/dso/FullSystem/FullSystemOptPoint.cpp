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

/*
 * KFBuffer.cpp
 *
 *  Created on: Jan 7, 2014
 *      Author: engelj
 */



#include "FullSystem/FullSystem.h"

#include "stdio.h"
#include "util/globalFuncs.h"
#include <Eigen/LU>
#include <algorithm>
#include "IOWrapper/ImageDisplay.h"
#include "util/globalCalib.h"

#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include "FullSystem/ImmaturePoint.h"
#include "FullSystem/ResidualProjections.h"
#include "math.h"



namespace dso
{

/**
 * @brief Calculate some residual values for the immature points
 * 
 * Will only calculate the depth Hessian
 * Calculates the energy residual and values that are helpful for point optimizations
 * 
 * @param HCalib 			Calibration matrices
 * @param outlierTHSlack 	Outlier threshold
 * @param tmpRes 			Struct storing residual information
 * @param Hdd 				
 * @param bd 				
 * @param idepth 			Input inverse depth
 * @return double 			EnergyLeft
 */
double FullSystem::linearizeIMResidual(
		CalibHessian *  HCalib, const float outlierTHSlack,
		ImmaturePointResidual& tmpRes, const FrameFramePrecalc* precalc,
		const float u_, const float v_, const float* color, const float* weights,
		float &Hdd, float &bd,
		float idepth)
{
	if(tmpRes.state_state == ResState::OOB)
		{ tmpRes.state_NewState = ResState::OOB; return tmpRes.state_energy; }

	float energyLeft=0;
	// Get image
	const Eigen::Vector3f* dIl = tmpRes.target->dI;

	// Set transforms
	const Mat33f &PRE_RTll = precalc->PRE_RTll;
	const Vec3f &PRE_tTll = precalc->PRE_tTll;
	//const float * const Il = tmpRes.target->I;

	// Get photometric values
	Vec2f affLL = precalc->PRE_aff_mode;

	for(int idx=0;idx<PATTERNNUM;idx++)
	{
		int dx = PATTERNP[idx][0];
		int dy = PATTERNP[idx][1];

		float drescale, u, v, new_idepth;
		float Ku, Kv;
		Vec3f KliP;

		// Get intensity of point at transformed location
		if(!projectPoint(u_,v_, idepth, dx, dy, HCalib,
				PRE_RTll, PRE_tTll, drescale, u, v, Ku, Kv, KliP, new_idepth, globalCalib.wG[0], globalCalib.hG[0]))
			{tmpRes.state_NewState = ResState::OOB; return tmpRes.state_energy;}

		// Get the new coordinates
		tmpRes.centerProjectedTo = Vec3f(Ku, Kv, new_idepth);

		Vec3f hitColor = (getInterpolatedElement33(dIl, Ku, Kv, globalCalib.wG[0], globalCalib.hG[0]));

		if(!std::isfinite((float)hitColor[0])) {tmpRes.state_NewState = ResState::OOB; return tmpRes.state_energy;}
		
		// Calculate residual
		float residual = hitColor[0] - (affLL[0] * color[idx] + affLL[1]);
		// Huber loss
		float hw = fabsf(residual) < globalSettings.setting_huberTH ? 1 : globalSettings.setting_huberTH / fabsf(residual);
		energyLeft += weights[idx]*weights[idx]*hw *residual*residual*(2-hw);

		// Depth derivative
		// r = (I_j[u_j,v_j] - b_j) - a_j/a_i * (I_i[u_i,v_i] - b_i)
		// ptp = RK[u,v,1]^T+tp
		// u_j = f_x*ptp_x/ptp_z+c_x, v_j = f_y*ptp_y/ptp_z+c_y

		// dr/dp = dI_j/du_j*du_j/dp + dI_j/dv_j*dv_j/dp
		// du_j/dp = f_x/ptp_z * (t_x+t_z*(ptp_x/ptp_z))
		// dv_j/dp = f_y/ptp_z * (t_y+t_z*(ptp_y/ptp_z))
		float dxInterp = hitColor[1]*HCalib->fxl();
		float dyInterp = hitColor[2]*HCalib->fyl();
		float d_idepth = derive_idepth(PRE_tTll, u, v, dx, dy, dxInterp, dyInterp, drescale);

		// Huber weight
		hw *= weights[idx]*weights[idx];

		Hdd += (hw*d_idepth)*d_idepth;
		bd += (hw*residual)*d_idepth;
	}

	if(energyLeft > IMenergyTH*outlierTHSlack)
	{
		energyLeft = IMenergyTH*outlierTHSlack;
		tmpRes.state_NewState = ResState::OUTLIER;
	}
	else
	{
		tmpRes.state_NewState = ResState::IN;
	}

	tmpRes.state_NewEnergy = energyLeft;
	return energyLeft;
};

/**
 * @brief Helper function to create Point Hessians from immature points
 * 
 * @param imh 
 * @param precalcList 
 * @param u_ 
 * @param v_ 
 * @param depth_ 
 * @param colour_ 
 * @param weights_ 
 * @return true 
 * @return false 
 */
bool FullSystem::optimizePointHandler(ImmaturePointTemporaryHessian* imh, const FRAMEPRECALCLIST precalcList, 
	const float u_, const float v_, const float depth_, const float* colour_, const float* weights_)
{
	bool print = false;

	imh->lastEnergy = 0;
	imh->lastHdd=0;
	imh->lastbd=0;
	imh->currentIdepth=depth_; // Initial depth from immature point

	// Initial calculations
	for(int i=0;i<imh->residuals.size();i++)
	{
		const FrameFramePrecalc* precalcSent = &(precalcList[imh->residuals[i].target->idx]);
		// Calculate residual of immature point for all connected frames
		imh->lastEnergy += linearizeIMResidual(&Hcalib, 1, imh->residuals[i], precalcSent, 
			u_, v_, colour_, weights_, imh->lastHdd, imh->lastbd, imh->currentIdepth);
		imh->residuals[i].state_state = imh->residuals[i].state_NewState;
		imh->residuals[i].state_energy = imh->residuals[i].state_NewEnergy;
	}

	if(!std::isfinite(imh->lastEnergy) || imh->lastHdd < globalSettings.setting_minIdepthH_act)
	{
		if(print)
			printf("OptPoint: Not well-constrained (%lu res, H=%.1f). E=%f. SKIP!\n",
				imh->residuals.size(), imh->lastHdd, imh->lastEnergy);
		return false;
	}

	if(print) printf("Activate point. %lu residuals. H=%f. Initial Energy: %f. Initial Id=%f\n" ,
			imh->residuals.size(), imh->lastHdd, imh->lastEnergy, imh->currentIdepth);

	// Optimize new values (depth) for activated point
	float lambda = 0.1;
	for(int iteration=0;iteration<globalSettings.setting_GNItsOnPointActivation;iteration++)
	{
		float H = imh->lastHdd;
		H *= 1+lambda;
		float step = (1.0/H) * imh->lastbd;
		float newIdepth = imh->currentIdepth - step;

		float newHdd=0; float newbd=0; float newEnergy=0;
		for(int i=0;i<imh->residuals.size();i++){
			const FrameFramePrecalc* precalcSent = &(precalcList[(imh->residuals[i]).target->idx]);
			newEnergy += linearizeIMResidual(&Hcalib, 1, imh->residuals[i], 
			precalcSent, u_, v_, colour_, weights_, 
			newHdd, newbd, newIdepth);
		}

		if(!std::isfinite(imh->lastEnergy) || newHdd < globalSettings.setting_minIdepthH_act)
		{
			if(print) printf("OptPoint: Not well-constrained (%lu res, H=%.1f). E=%f. SKIP!\n",
					imh->residuals.size(),
					newHdd,
					imh->lastEnergy);
			return false;
		}

		if(print) printf("%s %d (L %.2f) %s: %f -> %f (idepth %f)!\n",
				(true || newEnergy < imh->lastEnergy) ? "ACCEPT" : "REJECT",
				iteration,
				log10(lambda),
				"",
				imh->lastEnergy, newEnergy, newIdepth);

		if(newEnergy < imh->lastEnergy) // use new values and increase step
		{
			imh->currentIdepth = newIdepth;
			imh->lastHdd = newHdd;
			imh->lastbd = newbd;
			imh->lastEnergy = newEnergy;

			for(int i=0;i<imh->residuals.size();i++)
			{
				imh->residuals[i].state_state = imh->residuals[i].state_NewState;
				imh->residuals[i].state_energy = imh->residuals[i].state_NewEnergy;
			}

			lambda *= 0.5;
		}
		else // decrease step
		{
			lambda *= 5;
		}

		if(fabsf(step) < 0.0001*imh->currentIdepth)
			break;
	}
	
	return true;
}

/**
 * @brief Calculate the depth of points not used in tracking
 * 
 * @param imh 
 */
void FullSystem::optimizeUntracked(ImmaturePointHessian* imh)
{
	if(imh->status!=ImmaturePointHessian::imStatus::ACTIVE) return;
	if(imh->residuals.size() <= 0) return;

	bool print = false;

	if(!std::isfinite(imh->lastEnergy) || imh->lastHdd < globalSettings.setting_minIdepthH_act)
	{
		if(print)
			printf("OptPoint: Not well-constrained (%lu res, H=%.1f). E=%f. SKIP!\n",
				imh->residuals.size(), imh->lastHdd, imh->lastEnergy);
		imh->status = ImmaturePointHessian::imStatus::OUTLIER;
		return;
	}

	if(print) printf("Activate point. %lu residuals. H=%f. Initial Energy: %f. Initial Id=%f\n" ,
			imh->residuals.size(), imh->lastHdd, imh->lastEnergy, imh->currentIdepth);

	// Optimize new values (depth) for activated point
	float lambda = 0.1;
	for(int iteration=0;iteration<globalSettings.setting_GNItsOnPointActivation;iteration++)
	{
		float H = imh->lastHdd;
		H *= 1+lambda;
		float step = (1.0/H) * imh->lastbd;
		float newIdepth = imh->currentIdepth - step;

		float newHdd=0; float newbd=0; float newEnergy=0;
		for(int i=0;i<imh->residuals.size();i++){
			const FrameFramePrecalc* precalcSent = &(imh->host->targetPrecalc[(imh->residuals[i]).target->idx]);
			newEnergy += linearizeIMResidual(&Hcalib, globalSettings.setting_energyOutlierMultiple, imh->residuals[i], 
			precalcSent, imh->u, imh->v, imh->color, imh->weights, 
			newHdd, newbd, newIdepth);
		}

		if(!std::isfinite(imh->lastEnergy) || newHdd < globalSettings.setting_minIdepthH_act)
		{
			if(print) printf("OptPoint: Not well-constrained (%lu res, H=%.1f). E=%f. SKIP!\n",
					imh->residuals.size(),
					newHdd,
					imh->lastEnergy);
			imh->status = ImmaturePointHessian::imStatus::OUTLIER;
			return;
		}

		if(print) printf("%s %d (L %.2f) %s: %f -> %f (idepth %f)!\n",
				(true || newEnergy < imh->lastEnergy) ? "ACCEPT" : "REJECT",
				iteration,
				log10(lambda),
				"",
				imh->lastEnergy, newEnergy, newIdepth);

		if(newEnergy < imh->lastEnergy) // use new values and increase step
		{
			imh->currentIdepth = newIdepth;
			imh->lastHdd = newHdd;
			imh->lastbd = newbd;
			imh->lastEnergy = newEnergy;

			for(int i=0;i<imh->residuals.size();i++)
			{
				imh->residuals[i].state_state = imh->residuals[i].state_NewState;
				imh->residuals[i].state_energy = imh->residuals[i].state_NewEnergy;
			}

			lambda *= 0.5;
		}
		else // decrease step
		{
			lambda *= 5;
		}

		if(fabsf(step) < 0.0001*imh->currentIdepth)
			break;
	}

	// Remove OOB residuals
	for(int i=0;i<imh->residuals.size();i++){
		if(imh->residuals[i].state_state == ResState::OOB){
			imh->residuals[i] = imh->residuals.back();
			imh->residuals.pop_back();
			i--;
		}
	}

	unsigned int newNumGoodRes = 0;
	for(int i=0;i<imh->residuals.size();i++){
		if(imh->residuals[i].state_state == ResState::IN){
			newNumGoodRes++;
		}
	}
	imh->numGoodRes = newNumGoodRes;

	for(ImmaturePointResidual r : imh->residuals)
	{
		if(imh->imlastResiduals[0].first == &r)
			imh->imlastResiduals[0].second = r.state_state;
		else if(imh->imlastResiduals[1].first == &r)
			imh->imlastResiduals[1].second = r.state_state;
	}

	for(int i=0;i<imh->residuals.size();i++){
		if(imh->residuals[i].state_state == ResState::IN){
			FrameFramePrecalc precalcSent = imh->host->targetPrecalc[(imh->residuals[i]).target->idx];
			Vec3f ptp_inf = precalcSent.PRE_KRKiTll * Vec3f(imh->u,imh->v,1);	// projected point assuming infinite depth.
			Vec3f ptp = ptp_inf + precalcSent.PRE_KtTll*(imh->currentIdepth);	// projected point with real depth.
			float relBS = 0.01*((ptp_inf.head<2>() / ptp_inf[2])-(ptp.head<2>() / ptp[2])).norm();

		if(relBS > imh->maxRelBaseline)
			imh->maxRelBaseline = relBS;
		}
	}

	return;
}

/**
 * @brief Do optimization calculations for immature points that are being activated
 * 
 * For all of the active frames
 * - Starts by calculating an optimized depth value
 * - Checks the energy from the optimization to determine if the point should count as visible in a frame
 * - Creates a PointHessian struct for the activated point and frame with the immature point values and new depth
 * 
 * @param point 			List of immature points that are to be optimized
 * @param minObs 
 * @param residuals 		Residual calculations
 * @return PointHessian* 	Output array of activated points
 */
PointHessian* FullSystem::optimizeImmaturePoint(
		ImmaturePoint* point, int minObs,
		ImmaturePointTemporaryHessian* imh)
{
	for(FrameHessian* fh : frameHessians) // for all active frames
	{
		// Initialize variables for all connected frames
		if(fh != point->host)
		{
			ImmaturePointResidual tempRes;
			tempRes.state_NewEnergy = tempRes.state_energy = 0;
			tempRes.state_NewState = ResState::OUTLIER;
			tempRes.state_state = ResState::IN;
			tempRes.target = fh;
			imh->residuals.push_back(tempRes);
		}
	}
	assert(imh->residuals.size() == ((int)frameHessians.size()-1));

	bool print = false;

	if(!optimizePointHandler(imh, point->host->targetPrecalc, 
		point->u, point->v, (point->idepth_max+point->idepth_min)*0.5f,
		point->color, point->weights)){
		return 0;
	}

	if(!std::isfinite(imh->currentIdepth))
	{
		printf("MAJOR ERROR! point idepth is nan after initialization (%f).\n", imh->currentIdepth);
		return (PointHessian*)((long)(-1));		// yeah I'm like 99% sure this is OK on 32bit systems.
	}


	imh->numGoodRes=0;
	for(int i=0;i<imh->residuals.size();i++)
		if(imh->residuals[i].state_state == ResState::IN) imh->numGoodRes++;

	if(imh->numGoodRes < minObs)
	{
		if(print) printf("OptPoint: OUTLIER!\n");
		return (PointHessian*)((long)(-1));		// 99% sure this is OK on 32bit systems.
	}

	// Set new PointHessian and PointFrameResidual structs for activated points
	PointHessian* p = new PointHessian(point, globalSettings);
	if(!std::isfinite(p->energyTH)) {delete p; return (PointHessian*)((long)(-1));}

	p->lastResiduals[0].first = 0;
	p->lastResiduals[0].second = ResState::OOB;
	p->lastResiduals[1].first = 0;
	p->lastResiduals[1].second = ResState::OOB;
	p->setIdepthZero(imh->currentIdepth);
	p->setIdepth(imh->currentIdepth);
	p->setPointStatus(PointHessian::ACTIVE);

	// Do all of the required optimization calculations for the new points
	for(int i=0;i<imh->residuals.size();i++)
		if(imh->residuals[i].state_state == ResState::IN)
		{
			PointFrameResidual* r = new PointFrameResidual(std::addressof(globalCalib), p, p->host, imh->residuals[i].target, std::addressof(globalSettings));
			r->state_NewEnergy = r->state_energy = 0;
			r->state_NewState = ResState::OUTLIER;
			r->setState(ResState::IN);
			p->residuals.push_back(r);

			if(r->target == frameHessians.back())
			{
				p->lastResiduals[0].first = r;
				p->lastResiduals[0].second = ResState::IN;
			}
			else if(r->target == (frameHessians.size()<2 ? 0 : frameHessians[frameHessians.size()-2]))
			{
				p->lastResiduals[1].first = r;
				p->lastResiduals[1].second = ResState::IN;
			}
		}

	if(print) printf("Point activated!\n");

	statistics_numActivatedPoints++;
	return p;
}

/**
 * @brief Do optimization calculations for immature points that are being activated
 * 
 * Outputs a point that won't be used for tracking
 * 
 * For all of the active frames
 * - Starts by calculating an optimized depth value
 * - Checks the energy from the optimization to determine if the point should count as visible in a frame
 * - Creates a untracked point struct for the activated point and frame with the immature point values and new depth
 * 
 * @param point 			List of immature points that are to be optimized
 * @param minObs 
 * @param residuals 		Residual calculations
 * @return ImmaturePointHessian* 	Output array of activated points
 */
ImmaturePointHessian* FullSystem::convertImmaturePoint(
		ImmaturePoint* point, int minObs,
		ImmaturePointTemporaryHessian* imh)
{
	for(FrameHessian* fh : frameHessians) // for all active frames
	{
		// Initialize variables for all connected frames
		if(fh != point->host)
		{
			ImmaturePointResidual tempRes;
			tempRes.state_NewEnergy = tempRes.state_energy = 0;
			tempRes.state_NewState = ResState::OUTLIER;
			tempRes.state_state = ResState::IN;
			tempRes.target = fh;
			imh->residuals.push_back(tempRes);
		}
	}
	assert(imh->residuals.size() == ((int)frameHessians.size()-1));

	bool print = false;

	if(!optimizePointHandler(imh, point->host->targetPrecalc, 
		point->u, point->v, (point->idepth_max+point->idepth_min)*0.5f,
		point->color, point->weights)){
		return (ImmaturePointHessian*)((long)(-1));
	}

	if(!std::isfinite(imh->currentIdepth))
	{
		printf("MAJOR ERROR! point idepth is nan after initialization (%f).\n", imh->currentIdepth);
		return (ImmaturePointHessian*)((long)(-1));		// yeah I'm like 99% sure this is OK on 32bit systems.
	}

	imh->numGoodRes=0;
	for(int i=0;i<imh->residuals.size();i++)
		if(imh->residuals[i].state_state == ResState::IN) imh->numGoodRes++;

	if(imh->numGoodRes < minObs)
	{
		if(print) printf("OptPoint: OUTLIER!\n");
		return (ImmaturePointHessian*)((long)(-1));		// 99% sure this is OK on 32bit systems.
	}

	// Set new PointHessian and PointFrameResidual structs for activated points
	ImmaturePointHessian* p = new ImmaturePointHessian(point, imh, imh->numGoodRes);
	p->status = ImmaturePointHessian::imStatus::ACTIVE;

	p->imlastResiduals[0].first = 0;
	p->imlastResiduals[0].second = ResState::OOB;
	p->imlastResiduals[1].first = 0;
	p->imlastResiduals[1].second = ResState::OOB;

	for(int i=0;i<p->residuals.size();i++){
		if(p->residuals[i].state_state == ResState::IN){
			FrameFramePrecalc precalcSent = p->host->targetPrecalc[(p->residuals[i]).target->idx];
			Vec3f ptp_inf = precalcSent.PRE_KRKiTll * Vec3f(p->u,p->v,1);	// projected point assuming infinite depth.
			Vec3f ptp = ptp_inf + precalcSent.PRE_KtTll*(p->currentIdepth);	// projected point with real depth.
			float relBS = 0.01*((ptp_inf.head<2>() / ptp_inf[2])-(ptp.head<2>() / ptp[2])).norm();

			if(relBS > p->maxRelBaseline)
				p->maxRelBaseline = relBS;

			if(p->residuals[i].target == frameHessians.back())
			{
				p->imlastResiduals[0].first = &(p->residuals[i]);
				p->imlastResiduals[0].second = ResState::IN;
			}
			else if(p->residuals[i].target == (frameHessians.size()<2 ? 0 : frameHessians[frameHessians.size()-2]))
			{
				p->imlastResiduals[1].first = &(p->residuals[i]);
				p->imlastResiduals[1].second = ResState::IN;
			}
		}
	}

	if(print) printf("Point activated!\n");

	statistics_numActivatedUnTrackedPoints++;
	return p;
}


}
