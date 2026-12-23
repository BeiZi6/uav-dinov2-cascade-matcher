#include "native.hpp"

namespace {
using Half=cv::float16_t;
Mat normalized(const Mat& input){
    Mat x=input-cv::mean(input)[0];
    double n=cv::norm(x);
    if(n>=1e-6)x/=n;else x.setTo(0);
    return x;
}
Dev templates(const vector<int>& ids,const vector<float>& angles){
    vector<Half> values(ids.size()*angles.size()*784);
    parallel(ids.size(),[&](int k){
        for(size_t r=0;r<angles.size();r++){
            int a=angles[r];auto &im=qs[ids[k]].im;
            auto reduced=asfloat(resize_to(a%90?rotate_at(im,a):rotate90(im,a/90),16,16));
            Mat smoothed;
            cv::GaussianBlur(reduced,smoothed,{3,3},0);
            vector<Mat> rgb;
            cv::split(inner(smoothed,1),rgb);
            Mat g=.299f*rgb[0]+.587f*rgb[1]+.114f*rgb[2],low;
            cv::blur(g,low,{3,3},{-1,-1},cv::BORDER_REPLICATE);
            Mat raw;cv::vconcat(rgb,raw);
            auto dst=values.data()+(k*angles.size()+r)*784;
            normalized(raw).convertTo(Mat(42,14,CV_16F,dst),CV_16F,.72);
            normalized(g-low).convertTo(Mat(14,14,CV_16F,dst+588),CV_16F,.28);
        }
    });
    return upload(values);
}
struct Bank {
    Dev tpl,raw,blurry,g,hp,gu,go,hu,ho,t0,j0,o0,t2,j2,o2,rgbhp,rgb,lab,direct;
    explicit Bank(int n){
        vector<int> blur(n),go_h(n),ho_h(n),ok0(n),ok2(n);
        // Fill in chunks to bound pinned and pageable memory on small hosts.
        tpl=Dev(n*5*676*4);raw=Dev(tpl.size);g=Dev(n*65536);hp=Dev(g.size);
        gu=Dev(n*50176);hu=Dev(gu.size);t0=Dev(gu.size);t2=Dev(gu.size);j0=Dev(4*gu.size);j2=Dev(j0.size);
        rgb=Dev(n*49152);lab=Dev(rgb.size);rgbhp=Dev(rgb.size*4);direct=Dev(n*7*65536);
        for(int start=0;start<n;start+=32){
            int b=min(32,n-start);
            vector<pair<Dev*,vector<unsigned char>>> host;
            for(auto p:{&tpl,&raw,&g,&hp,&gu,&hu,&t0,&j0,&t2,&j2,&rgb,&lab,&rgbhp,&direct})
                host.emplace_back(p,vector<unsigned char>(p->size/n*b));
            parallel(b,[&](int k){
                int i=start+k;auto &q=qs[i];
                auto dst=[&](int id){return host[id].second.data()+k*(host[id].first->size/n);};
                auto store=[&](int id,const Mat &m){m.copyTo(Mat(m.rows,m.cols,m.type(),dst(id)));};
                Mat a=gray(q.im),z=high(a),small=resize_to(a,32,32),smallhp=small-blur_g(small,1,5);
                blur[i]=q.blurry=deviation(inner(smallhp,3))<3.5;
                for(int t=0;t<5;t++){
                    q.tpl[t]=inner(rotate_at(smallhp,t*5-10),3).clone();
                    q.raw_tpl[t]=inner(rotate_at(small,t*5-10),3).clone();
                    normalized(q.tpl[t]).copyTo(Mat(26,26,CV_32F,dst(0)+2704*t));
                    normalized(q.raw_tpl[t]).copyTo(Mat(26,26,CV_32F,dst(1)+2704*t));
                }
                store(2,a);store(3,z);store(4,normalized(inner(a,8)));store(5,normalized(inner(z,8)));
                go_h[i]=deviation(inner(a,8))>=2;ho_h[i]=deviation(inner(z,8))>=.35;
                for(int r=0;r<2;r++){
                    Mat t;inner(blur_g(z,r?2.5:0),8).convertTo(t,CV_64F);
                    t-=cv::mean(t)[0];double norm=cv::norm(t);
                    (r?ok2:ok0)[i]=norm>=1e-6;t/=max(1e-6,norm);
                    t.convertTo(Mat(112,112,CV_32F,dst(6+2*r)),CV_32F);
                    Mat gx,gy,j(4,12544,CV_64F);
                    cv::Sobel(t,gx,CV_64F,1,0,3,.125);cv::Sobel(t,gy,CV_64F,0,1,3,.125);
                    for(int l=0;l<12544;l++){
                        double x=gx.ptr<double>()[l],y=gy.ptr<double>()[l],u=l%112-55.5,v=l/112-55.5;
                        j.at<double>(0,l)=x;j.at<double>(1,l)=y;j.at<double>(2,l)=u*x+v*y;j.at<double>(3,l)=u*y-v*x;
                    }
                    Mat m=j*j.t()+Mat::eye(4,4,CV_64F)*1e-6,inv=m.inv()*j;
                    inv.convertTo(Mat(4,12544,CV_32F,dst(7+2*r)),CV_32F);
                }
                Mat f=asfloat(q.im),hh=high(f);
                store(10,q.im);store(11,color(q.im,cv::COLOR_RGB2Lab));store(12,hh);
                memcpy(dst(13),z.data,65536);
                for(int t=0;t<6;t++){
                    Mat ch(128,128,CV_32F,dst(13)+(t+1)*65536);
                    cv::extractChannel(t<3?hh:f,ch,t%3);
                }
            });
            for(auto &[p,v]:host)put_gpu(p->p+p->size/n*start,v.data(),v.size());
        }
        blurry=upload(blur);go=upload(go_h);ho=upload(ho_h);o0=upload(ok0);o2=upload(ok2);
    }
};
struct Batch {
    const Jobs &jobs;
    Dev rgb,off,w,h;
    vector<int64_t> offsets;
    explicit Batch(const Jobs &jobs):jobs(jobs){
        vector<int> width,height;
        size_t bytes=0;
        for(auto &j:jobs){
            width.push_back(j.box.width);height.push_back(j.box.height);offsets.push_back(bytes);bytes+=j.pixels.size;
        }
        rgb=Dev(bytes);off=upload(offsets);w=upload(width);h=upload(height);
        for(size_t i=0;i<jobs.size();i++)copy_gpu(rgb.p+offsets[i],jobs[i].pixels.p,jobs[i].pixels.size);
    }
    vector<int> direct(const Bank &bank){
        vector<array<int,6>> rows;vector<pair<int,Rect>> pairs;
        vector<int> keep;
        for(int i=0;i<int(jobs.size());i++){
            auto &job=jobs[i];auto [s,cx,cy,scale,ang]=job.peak;
            int w=job.box.width,h=job.box.height;
            int x=nearbyint(cx-job.box.x),y=nearbyint(cy-job.box.y);
            int x0=max(0,x-228),y0=max(0,y-228),rw=(min(w,x+228)-x0)/3*3,rh=(min(h,y+228)-y0)/3*3;
            if(scale<360||scale>408||fmod(ang,90)!=0||min(rw,rh)<384){keep.push_back(i);continue;}
            int k=int(ang/90)&3,stride=w*3;
            int col=k==1||k==2?rw-1:0,row=k>=2?rh-1:0;
            int dx[]={3,stride,-3,-stride},dy[]={stride,-3,-stride,3};
            rows.push_back({int(offsets[i])+(y0+row)*stride+3*(x0+col),dx[k],dy[k],(k%2?rh:rw)/3,(k%2?rw:rh)/3,job.q});
            pairs.push_back({i,{x0+job.box.x,y0+job.box.y,rw,rh}});
        }
        int n=rows.size();if(!n)return keep;
        Dev meta=upload(rows),work(n*9*2*129*129*4),centers(n*8),phases(n*9*16),patches(n*49152),stats(n*20);
        kernel("al_direct_match",n,512,rgb.p,meta.p,bank.direct.p,work.p,centers.p);
        kernel("al_direct_phase",{n,9},512,rgb.p,meta.p,bank.direct.p,work.p,centers.p,phases.p);
        kernel("al_direct_finish",n,512,rgb.p,meta.p,bank.direct.p,work.p,centers.p,phases.p,patches.p,stats.p);
        auto values=stats.read<array<float,5>>();
        vector<int> accepted;vector<Hit> hits(n);
        for(int k=0;k<n;k++){
            auto &a=values[k];
            if(a[0]>=.985f&&all_of(a.begin(),a.end(),[](float x){return isfinite(x);}))accepted.push_back(k);
            else keep.push_back(pairs[k].first);
        }
        vector<Mat> pixels(n);
        for(int k:accepted){pixels[k].create(128,128,CV_8UC3);get_gpu(pixels[k].data,patches.p+49152*k,49152);}
        sync_gpu();
        parallel(accepted.size(),[&](int t){
            int k=accepted[t];auto [i,r]=pairs[k];auto &job=jobs[i];
            auto [hp,x,y,l1,rim]=values[k];Point2d d[]={{x,y},{r.width-y,x},{r.width-x,r.height-y},{y,r.height-x}};
            auto &hit=hits[k];hit=score_patch(qs[job.q].im,pixels[k],1);
            hit.direct=hp;hit.rim=rim;hit.dl1=hit.l1;hit.hp=max(double(hp),hit.hp);hit.block=max(double(rim),hit.block);
            hit.center=Point2d(r.tl())+d[int(job.peak[4]/90)&3];
        });
        for(int k:accepted){
            auto &job=jobs[pairs[k].first];auto &q=qs[job.q];
            if(!q.hits.count(job.j)||q.hits[job.j].dl1>hits[k].l1)q.update(job.j,move(hits[k]));
        }
        sort(keep.begin(),keep.end());return keep;
    }
    void verify(const Bank& b);
};
struct Result {
    H h;
    int alive,retry;
    float valid,hp,zn;
    array<float,10> m;
    Mat patch;
};
struct Ecc {
    int n;
    Dev ws,warped,valid,hp,zn,alive,retry,active,metrics,ids,pixels;
    Ecc(int n):n(n),ws(n*128000*4),warped(n*144*144*3),valid(n*4),hp(n*4),zn(n*4),alive(n*4),
        retry(n*4,true),active(n*4),metrics(n*40,true),ids((n+1)*4,true),pixels(n*49152){}
    vector<Result> score(const Bank& b,P qi,P h,bool main,P roi_p=0,P init_p=0,P jobs2_p=0,P q2_p=0,P r2_p=0,P sigma_p=0,P seeds_p=0,vector<int>* retries_out=nullptr){
        kernel("al_align_active",1,256,alive.p,b.blurry.p,qi,main?retry.p:P(0),valid.p,hp.p,zn.p,active.p,n);
        if(retries_out)kernel("al_align_retries",1,1,retry.p,b.blurry.p,qi,roi_p,hp.p,h,init_p,jobs2_p,q2_p,r2_p,sigma_p,seeds_p,n);
        kernel("al_align_score_warped_patch_batch",n,256,warped.p,valid.p,qi,active.p,b.g.p,b.hp.p,b.rgbhp.p,b.rgb.p,b.lab.p,ws.p,metrics.p);
        kernel("al_align_patch",n,256,warped.p,active.p,valid.p,metrics.p,ids.p,pixels.p);
        size_t hom_b=size_t(n)*72,stat_b=size_t(13*n)*4,flag_b=size_t(3*n+1)*4,ret_b=retries_out?size_t(2*n+1)*4:0;
        auto &pin=staging_d2h(hom_b+stat_b+flag_b+ret_b);
        auto *base_ptr=pin.as<unsigned char>();
        auto *hom=reinterpret_cast<H*>(base_ptr);
        auto *stats=reinterpret_cast<float*>(base_ptr+hom_b);
        auto *flags=reinterpret_cast<int*>(base_ptr+hom_b+stat_b);
        auto *ret_ptr=reinterpret_cast<int*>(base_ptr+hom_b+stat_b+flag_b);
        get_gpu(hom,h,hom_b);
        get_gpu(stats,valid.p,n*4);get_gpu(stats+n,hp.p,n*4);get_gpu(stats+2*n,zn.p,n*4);
        get_gpu(stats+3*n,metrics.p,n*40);
        get_gpu(flags,alive.p,n*4);get_gpu(flags+n,retry.p,n*4);get_gpu(flags+2*n,ids.p,(n+1)*4);
        if(retries_out)get_gpu(ret_ptr,jobs2_p,ret_b);
        sync_gpu();
        vector<Result> out(n);
        for(int k=0;k<n;k++){
            auto &v=out[k];v.h=hom[k];v.valid=stats[k];v.hp=stats[n+k];v.zn=stats[2*n+k];
            v.alive=flags[k];v.retry=flags[n+k];copy_n(stats+3*n+10*k,10,v.m.data());
        }
        int count=flags[2*n];
        vector<int> id_list(flags+2*n+1,flags+2*n+1+count);
        if(retries_out)retries_out->assign(ret_ptr,ret_ptr+2*n+1);
        if(count){
            size_t pb=size_t(count)*49152;
            auto &ppin=staging_d2h(pb);
            get_gpu(ppin.ptr,pixels.p,pb);sync_gpu();
            Mat raw(128*count,128,CV_8UC3,ppin.ptr);
            for(int k=0;k<count;k++)out.at(id_list[k]).patch=raw.rowRange(k*128,k*128+128).clone();
        }
        return out;
    }
};
void Batch::verify(const Bank &b){
    auto keep=direct(b);int n=keep.size();if(!n)return;
    vector<float> x,y,scale,angle,prior;vector<int> query;
    for(int i:keep){
        auto &job=jobs[i];auto [s,cx,cy,side,a]=job.peak;
        query.push_back(job.q);prior.push_back(s);x.push_back(cx-job.box.x);y.push_back(cy-job.box.y);scale.push_back(side);angle.push_back(a);
    }
    Dev qi(n*4),roi(n*4),cc(n*4),mat(n*72),indices((n+1)*4);
    {
        auto src=upload(keep),q=upload(query),cx=upload(x),cy=upload(y),sc=upload(scale),ang=upload(angle);
        Dev rg(n*96*96*4),valid(n*4),side(n*4),data(n*9*24),winners(n*20);
        kernel("al_align_coarse_prep_rg",n,256,rgb.p,off.p,w.p,h.p,src.p,cx.p,cy.p,sc.p,ang.p,rg.p,valid.p,side.p);
        P p=data.p,d=n*24;
        kernel("al_align_coarse_match_6scales",{6,n},256,rg.p,valid.p,side.p,q.p,sc.p,b.tpl.p,b.raw.p,b.blurry.p,
               p,p+d,p+2*d,p+3*d,p+4*d,p+5*d,p+6*d,p+7*d,p+8*d);
        kernel("al_align_winners",blocks(n),256,data.p,valid.p,side.p,cx.p,cy.p,sc.p,ang.p,winners.p,n,0);
        kernel("al_align_compact",1,128,winners.p,upload(prior).p,q.p,src.p,n,indices.p,roi.p,qi.p,cc.p,mat.p);
    }
    auto ids=indices.read<int>();n=ids[0];if(!n)return;
    const int *rid=ids.data()+1;
    P nil=0;
    {
        Dev pad(n*152*152*4),tmp(pad.size),hp(pad.size),ok(n*4),scores(n*625*4),snap(n*4,true),skip(n*4),reuse(n*4);
        kernel("al_align_warp_pad152_batch",n,256,rgb.p,off.p,w.p,h.p,roi.p,mat.p,nil,pad.p,ok.p);
        kernel("al_align_snap_trans_grid25",{25,n},256,pad.p,ok.p,qi.p,nil,b.gu.p,b.go.p,scores.p);
        kernel("al_align_apply_snap_trans",n,1,scores.p,ok.p,nil,.25f,mat.p,snap.p);
        kernel("al_align_snap_masks",1,256,b.blurry.p,qi.p,snap.p,skip.p,reuse.p,n);
        kernel("al_align_warp_pad152_batch",n,256,rgb.p,off.p,w.p,h.p,roi.p,mat.p,reuse.p,pad.p,ok.p);
        kernel("al_align_hp152_batch",n,256,pad.p,ok.p,tmp.p,hp.p);
        kernel("al_align_snap_trans_grid25",{25,n},256,hp.p,ok.p,qi.p,skip.p,b.hu.p,b.ho.p,scores.p);
        kernel("al_align_apply_snap_trans",n,1,scores.p,ok.p,skip.p,.22f,mat.p,nil);
    }
    Dev jobs2((2*n+1)*4),q2(n*8),r2(n*8),sigma(n*8),seeds(n*144);
    vector<Result> out;
    vector<int> retries;
    {
        Ecc e(n);Dev init(n*72),zero(n*4,true);
        kernel("al_align_ecc_and_warp144_batch",n,256,rgb.p,off.p,w.p,h.p,roi.p,qi.p,cc.p,zero.p,
               b.g.p,b.hp.p,b.t0.p,b.j0.p,b.o0.p,b.t2.p,b.j2.p,b.o2.p,0,mat.p,init.p,e.ws.p,e.warped.p,
               e.valid.p,e.alive.p,e.hp.p,e.zn.p,e.retry.p);
        out=e.score(b,qi.p,mat.p,true,roi.p,init.p,jobs2.p,q2.p,r2.p,sigma.p,seeds.p,&retries);
    }
    vector<float> besthp,bestzn;vector<bool> eligible;
    for(auto &a:out){besthp.push_back(a.hp);bestzn.push_back(a.zn);eligible.push_back(a.valid>=.5&&a.m[3]<.90);}
    for(int start=0;start<retries[0];start+=128){
        int count=min(128,retries[0]-start);
        Ecc e(count);P q=q2.p+4*start,m=seeds.p+72*start;
        kernel("al_align_ecc_blur2_batch",count,256,rgb.p,off.p,w.p,h.p,r2.p+4*start,q,sigma.p+4*start,
               b.g.p,b.hp.p,b.t0.p,b.j0.p,b.o0.p,0,m,e.ws.p,e.warped.p,e.valid.p,e.alive.p,e.hp.p,e.zn.p);
        auto alt=e.score(b,q,m,false);
        for(int k=0;k<count;k++){
            int i=retries[1+start+k];auto &a=out[i],&v=alt[k];if(!v.alive)continue;
            besthp[i]=max(besthp[i],v.hp);bestzn[i]=max(bestzn[i],v.zn);
            if(eligible[i]&&(v.hp>=.14f||v.zn>=.38f)&&v.hp>=a.hp-.03f&&v.m[3]>a.m[3]+1e-4f){
                a.h=v.h;a.m=v.m;a.valid=v.valid;if(!v.patch.empty())a.patch=v.patch;
            }
        }
    }
    for(int k=0;k<n;k++){
        auto &a=out[k];auto &job=jobs[rid[k]];auto &q=qs[job.q];auto &m=a.m;
        if(!a.alive||a.patch.empty()||!(a.valid>=.45f&&a.valid<=1)||(m[3]<.14f&&m[0]<.38f)
            ||(a.retry&&besthp[k]<.14f&&bestzn[k]<.38f)||!all_of(m.begin(),m.end(),[](float x){return isfinite(x);}))continue;
        if(q.hits.count(job.j)&&q.hits[job.j].eff()>=m[3])continue;
        auto p=a.h.inv()*cv::Vec3d(63.5,63.5,1);
        if(!isfinite(p[0]+p[1]+p[2])||abs(p[2])<1e-8)continue;
        Hit v;v.center=job.offset()+Point2d(p[0]/p[2]+.5,p[1]/p[2]+.5);v.origin=job.offset();v.transform=a.h;v.transformed=true;
        v.patch=a.patch;v.valid=a.valid;v.zn=m[0];v.hp0=m[1];v.hp=m[3];v.rgb=m[4];v.lab=m[5];v.loc=m[6];v.ctr=m[7];v.l1=m[8];v.block=m[9];
        q.update(job.j,move(v));
    }
}
}

void scan(const vector<int>& ids,bool retry,int start,int end){
    static Dev primary,primary_angles,merged;
    int nq=ids.size(),n=images.size();
    vector<float> angles=retry?vector<float>{0,-7,7,90,180,270}:vector<float>{0};
    vector<int> scales=retry?vector<int>{324,384,444}:vector<int>{384};
    if(!start){
        primary=templates(ids,angles);primary_angles=upload(angles);merged=Dev(size_t(n)*nq*80);
        if(retry){
            vector<float> prior(size_t(n)*nq*20);
            parallel(n,[&](int j){
                for(int i=0;i<nq;i++)for(int k=0;k<20;k++)
                    prior[(size_t(j)*nq+i)*20+k]=qs[ids[i]].peaks[j][k/5][k%5];
            });
            merged.put(prior.data());
        }
    }
    int nv=angles.size(),m=nq*nv;
    map<pair<int,int>,vector<int>> groups;
    for(int j=start;j<end;j++)groups[{images[j].w,images[j].h}].push_back(j);
    for(auto &[dims,group]:groups)for(int scale:scales){
        auto [width,height]=dims;
        int w=(width+7)/8,h=(height+7)/8;
        int oh=max(16,int(nearbyint(height*16./scale))),ow=max(16,int(nearbyint(width*16./scale)));
        int gh=oh-15,gw=ow-15,area=gh*gw;
        int step=clamp(int((96ll<<20)/(1ll*area*max(m,784))),1,32);
        for(int pos=0;pos<int(group.size());pos+=step){
            auto js=slice(group,pos,step);int b=js.size(),count=b*(oh-2)*(ow-2),pixels=b*ow*oh;
            Dev src(b*h*w*3),resized(pixels*12),mono(count*4),f(count*16),patches(size_t(b)*area*784*2),sim(size_t(b)*area*m*2);
            for(int i=0;i<b;i++)copy_gpu(src.p+i*h*w*3,images[js[i]].small.p,h*w*3);
            kernel("al_nn_area",blocks(pixels),256,src.p,resized.p,h,w,oh,ow,pixels);
            kernel("al_nn_lowpass",blocks(count),256,resized.p,f.p,mono.p,oh,ow,count);
            kernel("al_nn_highpass",blocks(count),256,f.p,mono.p,oh-2,ow-2,count);
            kernel("al_corr_fused_unfold_norm_fp16_2d",{(gw+31)/32,(gh+3)/4,b},{32,4,1},f.p,patches.p,b,oh-2,ow-2,gh,gw,1,14);
            engine(loc_gemm_f16(primary.p,patches.p,m,b*area,784,sim.p,stream,0));
            int pool=gh>=3&&gw>=3,tk=min(4,pool?((gh+3)/4)*((gw+3)/4):area),pairs=b*nq;
            P d=pairs*tk*4;Dev vals(d*4);
            kernel("al_corr_fused_amax_pool5x5_topk4_2d",{nq,b},128,sim.p,primary_angles.p,vals.p,vals.p+d,vals.p+2*d,vals.p+3*d,
                   b,nq,nv,gh,gw,0,1,14,float(width)/ow,float(height)/oh,pool,tk);
            kernel("al_corr_merge",(pairs+127)/128,128,vals.p,merged.p,upload(js).p,nq,pairs,tk,float(scale),int(retry||scale!=scales.front()));
        }
    }
    if(end==n){
        auto result=merged.read<float>();
        parallel(nq,[&](int i){
            for(int j=0;j<n;j++)for(int k=0;k<20;k++)qs[ids[i]].peaks[j][k/5][k%5]=result[(j*nq+i)*20+k];
        });
        primary={};primary_angles={};merged={};
    }
}

static bool coarse_small(const Query &q,const Mat &small,const Peak &p){
    double scale=p[3]/8;
    int r=max(16,int(nearbyint(.85*max(20.,scale))));
    Rect rect(int(nearbyint(p[1]/8))-r,int(nearbyint(p[2]/8))-r,2*r,2*r);
    Rect cut=rect&Rect(0,0,small.cols,small.rows);
    if(min(cut.width,cut.height)<12)return false;
    Mat roi=Mat::zeros(rect.size(),CV_8UC3);
    small(cut).copyTo(roi(Rect(cut.tl()-rect.tl(),cut.size())));
    Mat g=gray(rotate90(roi,-int(nearbyint(p[4]/90))));
    double threshold=q.blurry?.18:.22;
    for(double m:{.78,.88,.96,1.04,1.14,1.26}){
        int side=max(32,int(nearbyint(64.*r/max(12.,scale*m))));
        if(side>96)continue;
        Mat src=resize_to(g,side,side,side<g.rows?cv::INTER_AREA:cv::INTER_LINEAR);
        Mat hp=src-blur_g(src,1,5);
        for(int i:{2,0,1,3,4}){
            Mat sim,raw;
            cv::matchTemplate(hp,q.tpl[i],sim,cv::TM_CCOEFF_NORMED);
            if(q.blurry){cv::matchTemplate(src,q.raw_tpl[i],raw,cv::TM_CCOEFF_NORMED);sim=.25*sim+.75*raw;}
            double peak;cv::minMaxLoc(sim,nullptr,&peak);
            if(peak>=threshold)return true;
        }
    }
    return false;
}
static bool resolved(Query &q,const vector<int> &close,const vector<int> &chosen,bool retry){
    if(q.ranking.empty())return false;
    int j=q.ranking.front();
    if(!retry){
        for(int k:close)if(!q.hits.count(k))return false;
    }
    int siblings=0;
    if(!retry)siblings=close.size();
    else for(int k:q.ranking)if(has(close,k)&&q.hits.at(k).hp>=.65)siblings++;
    if(int(q.ranking.size())<siblings)return false;
    auto &top=q.hits.at(j);
    double hp=top.eff(),other=0,l1=top.l1,block=top.block,valid=top.valid,dl=999;
    bool all_dir_l1_gt=true;
    for(int k:q.ranking)if(k!=j){
        auto &a=q.hits.at(k);
        other=max(other,a.eff());
        dl=min(dl,a.l1);
        if(a.direct&&!(a.dl1>l1+.75))all_dir_l1_gt=false;
    }
    dl-=l1;
    double margin=q.score-(q.ranking.size()>1?q.hits.at(q.ranking[1]).score:-1.);
    double gap=q.best()+1.;
    for(int k:q.raw)if(!has(q.ranking,k)&&!q.verified.count(k)){gap=q.best()-q.peak(k)[0];break;}
    if(q.intra(j)<.08&&!(hp>=.97&&block>=.80))return false;
    if(retry&&siblings>1&&top.direct&&top.direct>=.999&&valid==1.&&block>=.99&&l1<=.15
       &&margin>=5.&&hp>other&&gap>=.06&&dl>=.75&&all_dir_l1_gt)return true;
    if(hp-other<.025||(siblings>1&&margin<2.8))return false;
    if(valid>=.90&&block>=.88){
        if(top.direct&&hp>=.985&&l1<=1.5&&(siblings<=1||dl>=1.5))return true;
        if(hp>=.97&&hp-other>=.08)return true;
    }
    auto dead=[&](int cnt){
        int len=chosen.size();
        if(len<cnt)return false;
        int tail_len=min(len,6);
        if(tail_len<cnt)return false;
        for(int idx=len-cnt;idx<len;idx++){
            int k=chosen[idx];
            double v=q.hits.count(k)?q.hits.at(k).eff():1.;
            if(v>=.45)return false;
        }
        return true;
    };
    if(siblings<=1&&gap>=.12&&hp>=.955&&block>=.78&&l1<=3.&&other<.40&&valid>=.82)return true;
    bool edge=gap>=.18||(gap>=.06&&dead(4))||(hp>=.996&&l1<=.8&&other<.50);
    if(edge&&hp>=.88&&hp-other>=.12&&block>=.65&&valid>=.80)return true;
    if((gap>=.18||(gap>=.10&&dead(6)))&&hp>=.955&&l1<=3.5&&block>=.74&&valid>=.82&&margin>=2.8&&dl>=2.)return true;
    return false;
}
vector<int> align_queries(){
    int n=qs.size(),m=images.size();
    Bank bank(n);mark("bank");
    vector<int> pending=seq(n);
    for(auto &q:qs)for(auto &p:q.peaks)q.original.push_back(p[0]);
    for(int phase=0;phase<2&&!pending.empty();phase++){
        if(phase){
            vector<int> retry;
            for(int i:pending)if(qs[i].best()<.955)retry.push_back(i);
            if(!retry.empty()){
                scan(retry,true,0,m);
                for(int i:retry){
                    auto &q=qs[i];
                    for(auto it=q.verified.begin();it!=q.verified.end();){
                        if(q.peak(*it)[0]>q.original[*it][0]+1e-4)it=q.verified.erase(it);
                        else ++it;
                    }
                }
            }
            mark("pass_a_retry");
        }
        vector<double> hub(m);
        if(n>=16)parallel(m,[&](int j){
            vector<float> scores(n);for(int i=0;i<n;i++)scores[i]=qs[i].peak(j)[0];
            sort(scores.begin(),scores.end(),greater<float>());
            int offset=min(4,max(1,n/16)),k=min(32,max(4,n/4));
            hub[j]=.35f*(accumulate(scores.begin()+offset,scores.begin()+offset+k,0.f)/k);
        });
        vector<vector<int>> groups(n),chosen(n);
        vector<Jobs> rows(n);
        parallel(pending.size(),[&](int t){
            int i=pending[t];Query &q=qs[i];
            q.cal.resize(m);q.order=seq(m);q.raw=seq(m);
            for(int j=0;j<m;j++)q.cal[j]=float(q.peak(j)[0]-hub[j]);
            stable_sort(q.order.begin(),q.order.end(),[&](int a,int b){return q.cal[a]>q.cal[b];});
            stable_sort(q.raw.begin(),q.raw.end(),[&](int a,int b){return q.peak(a)[0]>q.peak(b)[0];});
            double best=q.best();
            if(best<(phase?.56:.72))return;
            auto &close=groups[i],&v=chosen[i];
            for(int j:first(q.raw,12))if(q.peak(j)[0]>=best-.06)close.push_back(j);
            v=close;
            if(phase)for(int k=0;k<min(12,m)&&v.size()<12;k++){
                int a=q.order[k],b=q.raw[k];double threshold=max(.45,best-.18);
                if(v.size()<4||q.peak(a)[0]>=threshold)append(v,a);
                if(v.size()<12&&q.peak(b)[0]>=threshold)append(v,b);
            }
            for(int j:v){
                auto &p=q.peak(j);
                if(q.hits.count(j)&&!(phase&&p[0]>q.original[j][0]))continue;
                if(!q.hits.count(j)&&q.verified.count(j))continue;
                rows[i].push_back({i,j,p,{},{}});
                if(has(close,j))for(int k=1;k<4;k++){
                    auto &alt=q.peaks[j][k];
                    if(alt[0]>=p[0]-.08&&hypot(alt[1]-p[1],alt[2]-p[2])>80)rows[i].push_back({i,j,alt,{},{}});
                }
            }
        });
        vector<Mat> reduced(m);
        auto filter=[&](int i,int j){return !has(groups[i],j)&&qs[i].peak(j)[0]<.78&&find(chosen[i].begin(),chosen[i].end(),j)-chosen[i].begin()>=4;};
        for(int i:pending)for(auto &row:rows[i])if(filter(i,row.j)&&reduced[row.j].empty()){
            auto &im=images[row.j];auto &dst=reduced[row.j];dst.create(im.sh(),im.sw(),CV_8UC3);
            get_gpu(dst.data,im.small.p,im.small.size);
        }
        sync_gpu();
        parallel(pending.size(),[&](int t){
            int i=pending[t];auto &v=rows[i];
            v.erase(remove_if(v.begin(),v.end(),[&](const Job& r){
                if(!filter(i,r.j))return false;
                if(coarse_small(qs[i],reduced[r.j],r.peak))return false;
                qs[i].verified.insert(r.j);
                return true;
            }),v.end());
        });
        Selected selected;
        map<pair<int,int>,int> planned,completed;
        for(int i:pending)for(auto &r:rows[i]){
            selected[r.j].push_back({i,r.peak});
            planned[{i,r.j}]++;
        }
        regions(selected,[&](const Jobs &jobs){
            Batch(jobs).verify(bank);
            for(auto &job:jobs)completed[{job.q,job.j}]++;
        });
        for(auto &[key,cnt]:planned)if(completed[key]==cnt)qs[key.first].verified.insert(key.second);
        parallel(pending.size(),[&](int t){
            int i=pending[t];auto &q=qs[i];
            if(chosen[i].empty())return;
            rank_group(q,false);
            if(resolved(q,groups[i],chosen[i],phase))q.lock=phase?"retry":"pass_b";
        });
        pending.erase(remove_if(pending.begin(),pending.end(),[](int i){return !qs[i].lock.empty();}),pending.end());
        mark(phase?"pass_b_retry":"pass_b");
    }
    return pending;
}
