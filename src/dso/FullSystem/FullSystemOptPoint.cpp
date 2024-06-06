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
#include "math.h"



namespace dso
{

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
		ImmaturePointHessian* imh)
{
	imh->nres = 0;
	for(FrameHessian* fh : frameHessians) // for all active frames
	{
		// Initialize variables for all connected frames
		if(fh != point->host)
		{
			imh->residuals[imh->nres].state_NewEnergy = imh->residuals[imh->nres].state_energy = 0;
			imh->residuals[imh->nres].state_NewState = ResState::OUTLIER;
			imh->residuals[imh->nres].state_state = ResState::IN;
			imh->residuals[imh->nres].target = fh;
			imh->nres++;
		}
	}
	assert(imh->nres == ((int)frameHessians.size())-1);

	bool print = false;

	imh->lastEnergy = 0;
	imh->lastHdd=0;
	imh->lastbd=0;
	imh->currentIdepth=(point->idepth_max+point->idepth_min)*0.5f; // Initial depth from immature point

	// Initial calculations
	for(int i=0;i<imh->nres;i++)
	{
		// Calculate residual of immature point for all connected frames
		imh->lastEnergy += point->linearizeResidual(&Hcalib, 1024, imh->residuals+i, imh->lastHdd, imh->lastbd, imh->currentIdepth);
		imh->residuals[i].state_state = imh->residuals[i].state_NewState;
		imh->residuals[i].state_energy = imh->residuals[i].state_NewEnergy;
	}

	if(!std::isfinite(imh->lastEnergy) || imh->lastHdd < globalSettings.setting_minIdepthH_act)
	{
		if(print)
			printf("OptPoint: Not well-constrained (%d res, H=%.1f). E=%f. SKIP!\n",
				imh->nres, imh->lastHdd, imh->lastEnergy);
		return 0;
	}

	if(print) printf("Activate point. %d residuals. H=%f. Initial Energy: %f. Initial Id=%f\n" ,
			imh->nres, imh->lastHdd, imh->lastEnergy, imh->currentIdepth);

	// Optimize new values (depth) for activated point
	float lambda = 0.1;
	for(int iteration=0;iteration<globalSettings.setting_GNItsOnPointActivation;iteration++)
	{
		float H = imh->lastHdd;
		H *= 1+lambda;
		float step = (1.0/H) * imh->lastbd;
		float newIdepth = imh->currentIdepth - step;

		float newHdd=0; float newbd=0; float newEnergy=0;
		for(int i=0;i<imh->nres;i++)
			newEnergy += point->linearizeResidual(&Hcalib, 1, imh->residuals+i, newHdd, newbd, newIdepth);

		if(!std::isfinite(imh->lastEnergy) || newHdd < globalSettings.setting_minIdepthH_act)
		{
			if(print) printf("OptPoint: Not well-constrained (%d res, H=%.1f). E=%f. SKIP!\n",
					imh->nres,
					newHdd,
					imh->lastEnergy);
			return 0;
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

			for(int i=0;i<imh->nres;i++)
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

	if(!std::isfinite(imh->currentIdepth))
	{
		printf("MAJOR ERROR! point idepth is nan after initialization (%f).\n", imh->currentIdepth);
		return (PointHessian*)((long)(-1));		// yeah I'm like 99% sure this is OK on 32bit systems.
	}


	imh->numGoodRes=0;
	for(int i=0;i<imh->nres;i++)
		if(imh->residuals[i].state_state == ResState::IN) imh->numGoodRes++;

	if(imh->numGoodRes < minObs)
	{
		if(print) printf("OptPoint: OUTLIER!\n");
		return (PointHessian*)((long)(-1));		// 99% sure this is OK on 32bit systems.
	}


	// Set new PointHessian and PointFrameResidual structs for activated points
	PointHessian* p = new PointHessian(point, &Hcalib, globalSettings);
	if(!std::isfinite(p->energyTH)) {delete p; return (PointHessian*)((long)(-1));}

	p->lastResiduals[0].first = 0;
	p->lastResiduals[0].second = ResState::OOB;
	p->lastResiduals[1].first = 0;
	p->lastResiduals[1].second = ResState::OOB;
	p->setIdepthZero(imh->currentIdepth);
	p->setIdepth(imh->currentIdepth);
	p->setPointStatus(PointHessian::ACTIVE);

// TODO
	//if (p->host->databaseNum>0){
	//	p->host->databasePoints[p->databaseID].isGood=true;
	//	p->host->databasePoints[p->databaseID].idepth=currentIdepth;
	//}

	// Do all of the required optimization calculations for the new points
	for(int i=0;i<imh->nres;i++)
		if(imh->residuals[i].state_state == ResState::IN)
		{
			PointFrameResidual* r = new PointFrameResidual(wG[0], hG[0], p, p->host, imh->residuals[i].target, std::addressof(globalSettings));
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
}
