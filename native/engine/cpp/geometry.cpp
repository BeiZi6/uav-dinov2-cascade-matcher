#include "native.hpp"

namespace {
double corr(const Mat &a,const Mat &b,const Mat &mask){
    cv::Scalar ma,sa,mb,sb;
    cv::meanStdDev(a,ma,sa,mask);cv::meanStdDev(b,mb,sb,mask);
    double den=sa[0]*sb[0];
    if(den<1e-12)return 0;
    Mat x=a-ma[0],y=b-mb[0];
    return cv::mean(x.mul(y),mask)[0]/den;
}
Mat mask_of(const Mat &im){
    Mat mask;cv::inRange(im,cv::Scalar(),cv::Scalar(),mask);
    cv::bitwise_not(mask,mask);
    mask.rowRange(0,2)=0;mask.rowRange(126,128)=0;
    mask.colRange(0,2)=0;mask.colRange(126,128)=0;
    return mask;
}
double sharp(const Mat &g,const Mat& hp,const Mat& mask={}){
    return deviation(hp,mask)/max(2.,deviation(g,mask));
}
vector<double> sigmas(double ratio){
    if(ratio>=.92)return {};
    if(ratio>=.80)return {.7,1.2};
    return {.45,.7,1.2,1.8,2.5};
}
H shift(double x,double y){return {1,0,x,0,1,y,0,0,1};}
vector<Point2f> corners(float size){return {{0,0},{size,0},{size,size},{0,size}};}
bool valid_matrix(const Mat& m,H& out){
    H h=H::eye();Mat tmp(3,3,CV_64F,h.val);
    m.convertTo(tmp.rowRange(0,m.rows),CV_64F);
    out=shift(8,8)*h*shift(-8,-8);
    double d=out(0,0)*out(1,1)-out(0,1)*out(1,0);
    if(!(d>=.65&&d<=1.55))return false;
    auto c=corners(127);vector<Point2f> p;cv::perspectiveTransform(c,p,out);
    for(int i=0;i<4;i++)if(!(cv::norm(c[i]-p[i])<=10.5))return false;
    double u=cv::norm(p[1]-p[0]),v=cv::norm(p[3]-p[0]);
    return max(u,v)<=1.35*max(1e-6,min(u,v));
}
optional<Hit> warp(const Mat &q,const Mat &im,H h,double minimum){
    H f=shift(8,8)*h;
    vector<Point2f> p;cv::perspectiveTransform(corners(143),p,f.inv());
    double x0=im.cols,y0=im.rows,x1=0,y1=0;
    for(auto &a:p){
        if(!isfinite(a.x)||!isfinite(a.y)||abs(a.x)>1e8||abs(a.y)>1e8)return {};
        x0=min(x0,floor(double(a.x))-12);y0=min(y0,floor(double(a.y))-12);
        x1=max(x1,ceil(double(a.x))+12);y1=max(y1,ceil(double(a.y))+12);
    }
    Rect box=Rect(Point2d(x0,y0),Point2d(x1,y1))&Rect(0,0,im.cols,im.rows);
    if(min(box.width,box.height)<=4)return {};
    Mat roi=im(box).clone();f=f*shift(box.x,box.y);
    double jac=(cv::norm(p[1]-p[0])+cv::norm(p[3]-p[0]))/288;
    if(jac>6.5){
        int w=max(16,int(nearbyint(roi.cols*1.05/jac))),h=max(16,int(nearbyint(roi.rows*1.05/jac)));
        double sx=double(roi.cols)/w,sy=double(roi.rows)/h;
        roi=resize_to(roi,w,h);f=f*H(sx,0,.5*sx-.5,0,sy,.5*sy-.5,0,0,1);
    }else if(jac>1.25){
        double sigma=.44*sqrt(jac*jac-1);
        if(sigma>=.25)roi=blur_g(roi,sigma,max(3,int(nearbyint(sigma*6))|1));
    }
    Mat warped,mask;
    cv::warpPerspective(roi,warped,f,{144,144},cv::INTER_CUBIC);
    cv::warpPerspective(Mat(roi.size(),CV_8U,cv::Scalar(255)),mask,f,{144,144},cv::INTER_NEAREST);
    double v=cv::countNonZero(inner(mask,8))/16384.;
    if(v<minimum)return {};
    auto hit=score_patch(q,warped,v);hit.transform=h;
    return hit;
}
optional<Hit> refine_photo(const Mat &im,H h,const Mat &query){
    auto best=warp(query,im,h,.45);
    if(!best||best->valid<.5||best->hp>=.992)return best;
    Mat q=gray(query),a=high(q),w=gray(best->patch);
    if(sharp(inner(q,4),inner(a,4))<.78*sharp(inner(w,4),inner(high(w),4)))w=blur_g(w,1.2);
    Mat qa=inner(a,8).clone(),wa=inner(high(w),8).clone();
    for(int k=0;k<2;k++){
        if(k&&best->hp>=.85)break;
        Mat cq=k?inner(blur_g(q,1.5,7),8).clone():blur_g(qa,1.5,7);
        Mat cw=k?inner(blur_g(w,1.5,7),8).clone():blur_g(wa,1.5,7);
        Mat fq=k?cq:qa,fw=k?cw:wa;
        Mat eu=Mat::eye(2,3,CV_32F);H corrected;
        if(best->hp<.85){
            try{
                cv::findTransformECC(cq,cw,eu,cv::MOTION_EUCLIDEAN,{3,20,1e-3},cv::noArray(),3);
                if(!valid_matrix(eu,corrected))eu=Mat::eye(2,3,CV_32F);
            }catch(const cv::Exception&){eu=Mat::eye(2,3,CV_32F);}
        }
        vector<H> candidates;Mat affine=eu.clone();
        try{
            cv::findTransformECC(fq,fw,affine,cv::MOTION_AFFINE,{3,40,1e-5},cv::noArray(),3);
            if(valid_matrix(affine,corrected))candidates.push_back(corrected);
        }catch(const cv::Exception&){}
        if(!k&&best->hp>=.45&&best->hp<.98){
            Mat projective=Mat::eye(3,3,CV_32F);
            (candidates.empty()?eu:affine).copyTo(projective.rowRange(0,2));
            try{
                cv::findTransformECC(fq,fw,projective,cv::MOTION_HOMOGRAPHY,{3,40,1e-5},cv::noArray(),3);
                if(valid_matrix(projective,corrected))candidates.push_back(corrected);
            }catch(const cv::Exception&){}
        }
        for(auto &c:candidates){
            auto alt=c.inv()*h;
            auto p=alt.inv()*cv::Vec3d(63.5,63.5,1);
            if(abs(p[2])<1e-8)continue;
            double x=p[0]/p[2]+.5,y=p[1]/p[2]+.5;
            if(!(x>=-64&&x<=im.cols+64&&y>=-64&&y<=im.rows+64))continue;
            auto hit=warp(query,im,alt,.50);
            if(hit&&hit->hp>best->hp+1e-5)best=move(hit);
        }
    }
    return best;
}
}

Hit score_patch(const Mat &query,const Mat &warped,double valid){
    Hit hit;
    int pad=(warped.rows-128)/2;
    Mat w=inner(warped,pad),mask=mask_of(w);
    hit.valid=valid;hit.patch=w;
    if(cv::countNonZero(mask)<64)return hit;
    Mat g=gray(query),qhp=high(g),full=gray(warped),wg=inner(full,pad),hp=high(full),best=inner(hp,pad);
    hit.zn=corr(g,wg,mask);hit.hp0=hit.hp=corr(qhp,best,mask);
    double sigma=0;
    if(hit.hp<.992)for(double s:sigmas(sharp(g,qhp,mask)/max(1e-4,sharp(wg,best,mask)))){
        Mat alt=inner(blur_g(hp,s),pad);double score=corr(qhp,alt,mask);
        if(score>hit.hp){best=alt;sigma=s;hit.hp=score;}
    }
    if(hit.hp<.25&&hit.zn<.45)return hit;
    vector<double> all,texture;
    double threshold=max(1.5,.35*deviation(qhp,mask));
    for(int i=0;i<16;i++){
        Rect r(2+i%4*31,2+i/4*31,31,31);
        if(cv::countNonZero(mask(r))<64)continue;
        all.push_back(corr(qhp(r),best(r),mask(r)));
        if(deviation(qhp(r),mask(r))>=threshold)texture.push_back(all.back());
    }
    auto &scores=texture.size()>=4?texture:all;
    if(!scores.empty()){
        sort(scores.begin(),scores.end());
        auto avg=[&](size_t n){return accumulate(scores.begin(),scores.begin()+n,0.)/n;};
        hit.loc=avg(scores.size()/4+1);hit.block=avg(min<size_t>(2,scores.size()));
    }
    Rect center(32,32,64,64);
    if(cv::countNonZero(mask(center))>=128)hit.ctr=corr(qhp(center),best(center),mask(center));
    Mat qf=asfloat(query),wf=blur_g(asfloat(warped),sigma);
    Mat ql=asfloat(color(query,cv::COLOR_RGB2Lab)),wl=asfloat(color(w,cv::COLOR_RGB2Lab));
    vector<Mat> qa,wa,qb,wb;
    cv::split(high(qf),qa);cv::split(inner(high(wf),pad),wa);cv::split(ql,qb);cv::split(wl,wb);
    for(int i=0;i<3;i++)hit.rgb+=corr(qa[i],wa[i],mask)/3;
    for(int i=1;i<3;i++)hit.lab+=corr(qb[i],wb[i],mask)/2;
    auto l1=[&](const Mat &a,const Mat &b){auto d=cv::mean(cv::abs(a-b),mask);return (d[0]+d[1]+d[2])/3;};
    hit.l1=.65*l1(qf,inner(wf,pad))+.35*l1(ql,wl);
    return hit;
}

bool needs_dense(const vector<cv::Vec4f>& pairs){
    if(pairs.size()<5)return true;
    try{
        vector<Point2f> x,y;
        x.reserve(pairs.size());y.reserve(pairs.size());
        for(auto p:pairs){
            for(float a:p.val)if(!isfinite(a))return true;
            x.emplace_back(p[0],p[1]);y.emplace_back(p[2],p[3]);
        }
        Mat mask,affine=cv::estimateAffinePartial2D(x,y,mask,cv::RANSAC,3);
        if(affine.empty()||!cv::checkRange(affine)||cv::countNonZero(mask)<5)return true;
        double scale=cv::norm(affine.col(0));
        if(!(scale>.55&&scale<1.7))return true;
        if(x.size()>=8){
            Mat good,projective=cv::findHomography(x,y,cv::RANSAC,3,good);
            if(!projective.empty()&&cv::checkRange(projective)&&cv::countNonZero(good)>=max(8.,cv::countNonZero(mask)*.9)){
                vector<Point2f> quad;cv::perspectiveTransform(corners(191),quad,projective);
                double area=cv::contourArea(quad);
                if(cv::isContourConvex(quad)&&area>12000&&area<85000)mask=good;
            }
        }
        vector<Point2f> inliers,hull;
        for(size_t i=0;i<x.size();i++)if(mask.data[i])inliers.push_back(x[i]);
        if(int(inliers.size())<18)return true;
        cv::convexHull(inliers,hull);
        double cov=cv::contourArea(hull)/(192*192);
        return cov<.38;
    }catch(const cv::Exception&){return true;}
}

optional<Hit> solve(const Query& query,const Mat& roi,Point2d offset,H matrix,const vector<cv::Vec4f>* pairs){
    try{
        vector<double> errors;
        double coverage=0;
        if(pairs){
            if(pairs->size()<5)return {};
            vector<Point2f> x,y;
            for(auto p:*pairs){
                for(float a:p.val)if(!isfinite(a))return {};
                x.emplace_back(p[0],p[1]);y.emplace_back(p[2],p[3]);
            }
            Mat mask,affine=cv::estimateAffinePartial2D(x,y,mask,cv::RANSAC,3);
            if(affine.empty()||!cv::checkRange(affine)||cv::countNonZero(mask)<5)return {};
            double scale=cv::norm(affine.col(0));
            if(!(scale>.55&&scale<1.7))return {};
            Mat full=Mat::eye(3,3,CV_64F);affine.copyTo(full.rowRange(0,2));
            if(x.size()>=8){
                Mat good,projective=cv::findHomography(x,y,cv::RANSAC,3,good);
                if(!projective.empty()&&cv::checkRange(projective)&&cv::countNonZero(good)>=max(8.,cv::countNonZero(mask)*.9)){
                    vector<Point2f> quad;cv::perspectiveTransform(corners(191),quad,projective);
                    double area=cv::contourArea(quad);
                    if(cv::isContourConvex(quad)&&area>12000&&area<85000){full=projective;mask=good;}
                }
            }
            vector<Point2f> projected,inliers,hull;cv::perspectiveTransform(x,projected,full);
            for(size_t i=0;i<x.size();i++)if(mask.data[i]){
                errors.push_back(cv::norm(projected[i]-y[i])*2/3);
                if(!isfinite(errors.back()))return {};
                inliers.push_back(x[i]);
            }
            cv::convexHull(inliers,hull);coverage=cv::contourArea(hull)/(192*192);
            if(coverage<.025)return {};
            matrix=matrix*H(full);
        }
        H forward=matrix*H(1.5,0,.25,0,1.5,.25,0,0,1);
        if(!cv::checkRange(forward)||abs(cv::determinant(forward))<1e-9)return {};
        auto result=refine_photo(roi,forward.inv(),query.im);
        if(!result||(!pairs&&result->hp<.15))return {};
        auto &v=*result;
        auto p=v.transform.inv()*cv::Vec3d(63.5,63.5,1);
        if(abs(p[2])<1e-8||!isfinite(p[0]+p[1]+p[2]))return {};
        v.center=offset+Point2d(p[0]/p[2]+.5,p[1]/p[2]+.5);
        if(pairs){
            v.matches=errors.size();v.coverage=coverage;v.err=median(errors);
            for(double d:errors){v.tight+=d<1;v.gauss+=exp(-.5*d*d);}
        }
        return result;
    }catch(const cv::Exception&){return {};}
}

void burst(const Mat &q,const vector<Hit*>& hits){
    for(auto v:hits)v->diff=0;
    if(hits.size()<2)return;
    Mat mask=mask_of(hits.front()->patch);
    for(auto h:hits)mask&=mask_of(h->patch);
    if(cv::countNonZero(mask)<256)return;
    Mat g=gray(q),hp=high(g);
    vector<Mat> grays;vector<double> ratios;
    for(auto h:hits){grays.push_back(gray(h->patch));auto &w=grays.back();ratios.push_back(sharp(w,high(w),mask));}
    double sigma=0;
    auto options=sigmas(sharp(g,hp,mask)/max(1e-4,median(ratios)));
    if(!options.empty()){
        options.insert(options.begin(),0);
        double best=-9;
        for(double s:options)for(auto& w:grays){
            double v=corr(hp,high(blur_g(w,s)),mask);
            if(v>best){best=v;sigma=s;}
        }
    }
    double chroma=0;
    auto channels=[&](const Mat &im,double s){
        vector<Mat> out,lab;
        cv::split(high(blur_g(asfloat(im),s)),out);
        cv::split(blur_g(asfloat(color(im,cv::COLOR_RGB2Lab)),s),lab);
        out.push_back(lab[1]);out.push_back(lab[2]);
        chroma=max(deviation(lab[1],mask),deviation(lab[2],mask));
        for(auto &x:out)x=(x-cv::mean(x,mask)[0])/max(1e-4,deviation(x,mask));
        return out;
    };
    auto qc=channels(q,sigma>=1.2?.7:0);
    auto weights=chroma>=.8?vector<double>{.24,.24,.24,.14,.14}:vector<double>{1./3,1./3,1./3};
    vector<vector<Mat>> wc;
    for(auto h:hits)wc.push_back(channels(h->patch,sigma>=1.2?hypot(sigma,.7):sigma));
    Mat variance=Mat::zeros(128,128,CV_32F);
    for(size_t c=0;c<weights.size();c++){
        Mat mu=Mat::zeros(128,128,CV_32F);
        for(auto &ch:wc)mu+=ch[c];
        mu/=double(wc.size());
        for(auto &ch:wc){Mat d=ch[c]-mu;variance+=d.mul(d)*(weights[c]/wc.size());}
    }
    Mat w=blur_g(variance,1,5);w.setTo(0,~mask);
    double total=cv::sum(w)[0];if(total<1e-5)return;
    w/=total;
    for(size_t c=0;c<weights.size();c++){
        Mat a=qc[c]-w.dot(qc[c]),aw=w.mul(a);double na=sqrt(aw.dot(a));
        if(na<=1e-6)continue;
        for(size_t i=0;i<wc.size();i++){
            Mat b=wc[i][c]-w.dot(wc[i][c]);double nb=sqrt(w.dot(b.mul(b)));
            if(nb>1e-6)hits[i]->diff+=weights[c]*aw.dot(b)/(na*nb);
        }
    }
}
