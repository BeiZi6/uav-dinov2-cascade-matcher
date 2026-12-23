#include "native.hpp"

namespace {
constexpr int batch=16,dense_batch=8,side=192,area=side*side;
using Points=vector<cv::Vec4f>;
using Trio=array<Dev,3>;
using Key=pair<int,int>;
using Rows=vector<pair<Key,Hit*>>;
const H small_to_query(2./3,0,-1./6,0,2./3,-1./6,0,0,1);

void crop(P src,int w,int h,P matrix,int size,P dst,bool mono){
    kernel("al_nn_warp_crop_fp16",blocks(size*size),256,src,mono?P(0):dst,mono?dst:P(0),matrix,w,h,size,size*size);
}
Trio encode(const Dev &pixels,int size,bool second=false){
    int b=pixels.size/(3*size*size),n=(size/14)*(size/14);
    int c=second?1024:768;
    Trio out{Dev(b*c*8),Dev(b*n*c*2),Dev(b*n*4)};
    engine((second?loc_run_enc_l:loc_run_enc_b)(pixels.p,b,size,size,out[0].p,out[1].p,out[2].p,stream));
    return out;
}
Dev resize_images(const vector<Mat>& ims,int size,int mode){
    Mat pixels(int(ims.size())*size,size,CV_8UC3);
    parallel(ims.size(),[&](int i){cv::resize(ims[i],pixels.rowRange(i*size,(i+1)*size),{size,size},0,0,mode);});
    return upload(pixels);
}
Trio encode_images(const vector<Mat>& ims,int size=196,int mode=cv::INTER_CUBIC,bool second=false){
    return encode(resize_images(ims,size,mode),size,second);
}
Trio row(const Trio& data,int i,int n){return {data[0].part(i,n),data[1].part(i,n),data[2].part(i,n)};}
template<class F> Dev stack(int n,F src){
    size_t stride=src(0).size;
    Dev dst(n*stride);
    for(int i=0;i<n;i++)copy_gpu(dst.p+i*stride,src(i).p,stride);
    return dst;
}
vector<cv::Vec2f> matches(const Dev &a,const Dev &b,int n,int c,float scale){
    int count=a.size/(n*c*2),rows=count*n;
    Dev sim(rows*n*2),x(rows*4),y(rows*4),out(rows*8);
    engine(loc_match_batch(a.p,b.p,count,n,c,sim.p,stream));
    kernel("al_nn_dual_norm",rows,256,sim.p,x.p,n,0,scale);
    kernel("al_nn_dual_norm",rows,256,sim.p,y.p,n,1,scale);
    kernel("al_nn_dual_max",rows,256,sim.p,x.p,y.p,out.p,n,scale);
    return out.read<cv::Vec2f>();
}
struct Features {
    Trio data;
    vector<int> ids;
};
// The 256 entries form an unordered partition. Sorting them changes RANSAC's sample order.
static vector<int> partition_points(const float *score){
    static thread_local vector<int> ids;
    ids.resize(area);
    iota(ids.begin(),ids.end(),0);
    int lo=0,hi=area-1;
    auto less=[&](int i,int j){return score[ids[i]]>score[ids[j]];};
    while(hi>lo+1){
        int mid=(lo+hi)/2;
        if(less(hi,mid))swap(ids[hi],ids[mid]);
        if(less(hi,lo))swap(ids[hi],ids[lo]);
        if(less(lo,mid))swap(ids[lo],ids[mid]);
        swap(ids[mid],ids[lo+1]);
        int l=lo+1,r=hi;
        for(;;){
            do{++l;}while(less(l,lo));
            do{--r;}while(less(lo,r));
            if(r<l)break;
            swap(ids[l],ids[r]);
        }
        swap(ids[lo],ids[r]);
        if(r>=256)hi=r-1;
        if(r<=256)lo=l;
    }
    if(hi==lo+1&&less(hi,lo))swap(ids[lo],ids[hi]);
    vector<int> out(ids.begin(),ids.begin()+256);
    for(int &i:out)if(score[i]<=0)i=-1;
    return out;
}
Features keypoints(const Dev& image){
    int b=image.size/(area*2),n=b*area;
    Dev logits(n/64*130),desc(n*8),raw(n*4),kept(n*4);
    engine(loc_run_kp(image.p,b,side,side,logits.p,desc.p,stream));
    kernel("al_nn_prob",blocks(n),256,logits.p,raw.p,side,n);
    kernel("al_nn_nms",blocks(n),256,raw.p,kept.p,side,n);
    auto scores=kept.read<float>();
    Features result{{Dev(b*256*4),Dev(b*256*512),Dev(b*256)},vector<int>(b*256,-1)};
    parallel(b,[&](int i){
        auto ids=partition_points(scores.data()+i*area);
        copy(ids.begin(),ids.end(),result.ids.begin()+256*i);
    });
    auto &a=result.data;
    kernel("al_nn_sample",b*256,256,desc.p,upload(result.ids).p,a[0].p,a[1].p,a[2].p,side,256);
    return result;
}
Trio backbone(const Dev& gray){
    int n=gray.size/2;
    Trio dst{Dev(n*8),Dev(n*16),Dev(n*32)};
    engine(loc_run_dense_bb(gray.p,n/area,side,side,dst[0].p,dst[1].p,dst[2].p,stream));return dst;
}
H matrix(const Job& job,double zoom,bool flip){
    auto [score,x,y,s,a]=job.peak;
    double theta=(fmod(a,90)==0?a:-a)*CV_PI/180,c=cos(theta)*s*zoom/side,t=sin(theta)*s*zoom/side;
    double u=flip?-c:c,v=flip?-t:t;
    return H(u,-t,x-.5-job.box.x-(u-t)*95.5,v,c,y-.5-job.box.y-(v+c)*95.5,0,0,1);
}
struct Matching {
    vector<Trio> encoded,encoded2,levels;
    vector<Features> features;
    vector<Dev> gray;
    Matching():encoded(qs.size()),encoded2(qs.size()),levels(qs.size()),features(qs.size()),gray(qs.size()){}
    void evaluate(const Rows& rows,bool second){
        if(rows.empty())return;
        auto &cache=second?encoded2:encoded;
        vector<int> missing;
        for(auto &[key,v]:rows)if(!cache[key.first][0].p)append(missing,key.first);
        for(size_t k=0;k<missing.size();k+=batch){
            auto ids=slice(missing,k,batch);vector<Mat> ims;
            for(int q:ids)ims.push_back(qs[q].im);
            auto data=encode_images(ims,196,cv::INTER_CUBIC,second);
            for(size_t i=0;i<ids.size();i++)cache[ids[i]]=row(data,i,ids.size());
        }
        constexpr size_t stage=128,bytes=196*196*3;
        vector<P> all_qg(rows.size()),all_qd(rows.size()),all_qc(rows.size());
        for(size_t i=0;i<rows.size();i++){
            auto &c=cache[rows[i].first.first];
            all_qg[i]=c[0].p;all_qd[i]=c[1].p;all_qc[i]=c[2].p;
        }
        Dev d_qg=upload(all_qg),d_qd=upload(all_qd),d_qc=upload(all_qc),all_out(rows.size()*8);
        static thread_local Pinned stage_pin[2];
        stage_pin[0].ensure(stage*bytes);stage_pin[1].ensure(stage*bytes);
        void *p0=stage_pin[0].ptr,*p1=stage_pin[1].ptr;
        CUevent dma_done[2];
        check(cuEventCreate(&dma_done[0],CU_EVENT_DISABLE_TIMING));
        check(cuEventCreate(&dma_done[1],CU_EVENT_DISABLE_TIMING));
        bool dma_pending[2]={false,false};
        auto resize_stage=[&rows,p0,p1](size_t start,int slot){
            size_t cnt=min<size_t>(128,rows.size()-start);
            Mat pixels(int(cnt)*196,196,CV_8UC3,slot?p1:p0);
            parallel(cnt,[&](int i){cv::resize(rows[start+i].second->patch,pixels.rowRange(i*196,(i+1)*196),{196,196},0,0,cv::INTER_CUBIC);});
            return cnt*bytes;
        };
        int slot=0;
        future<size_t> next_resize;
        Dev pixels;
        for(size_t k=0;k<rows.size();k+=batch){
            if(k%stage==0){
                size_t nb=k?next_resize.get():resize_stage(0,slot);
                pixels=Dev(nb);pixels.put(slot?p1:p0);
                check(cuEventRecord(dma_done[slot],stream));
                dma_pending[slot]=true;
                if(k+stage<rows.size()){
                    int next_slot=slot^1;
                    if(dma_pending[next_slot])check(cuEventSynchronize(dma_done[next_slot]));
                    next_resize=async(launch::async,[resize_stage,start=k+stage,next_slot]{
                        return resize_stage(start,next_slot);
                    });
                }
                slot^=1;
            }
            int b=min<int>(batch,rows.size()-k);
            auto data=encode(pixels.view(k%stage*bytes,b*bytes),196,second);
            kernel("al_nn_similarity",b,256,d_qg.p+k*sizeof(P),d_qd.p+k*sizeof(P),d_qc.p+k*sizeof(P),
                   data[0].p,data[1].p,data[2].p,all_out.p+8*k,196,second?1024:768);
        }
        auto scores=all_out.read<cv::Vec2f>();
        check(cuEventDestroy(dma_done[0]));
        check(cuEventDestroy(dma_done[1]));
        for(size_t i=0;i<rows.size();i++){
            Hit &a=*rows[i].second;
            a.global=second?.55f*float(a.global)+.45f*scores[i][0]:scores[i][0];
            a.diag=second?.55f*float(a.diag)+.45f*scores[i][1]:scores[i][1];
        }
    }
    void dual(const Rows& rows,bool initial,bool texture=false){
        evaluate(rows,false);
        Rows active;
        auto viable=[](const Hit& a,double d){
            return a.matches||(a.hp>=.45&&d>=.40)||(d>=.50&&(a.hp>=.28||a.zn>=.55));
        };
        for(auto &[key,v]:rows){
            auto &a=*v;
            // The normalized diagonal is capped at 1.01, including half precision roundoff.
            a.embedded=false;
            if(texture||viable(a,.55f*float(a.diag)+.45*1.01+1e-6))
                active.emplace_back(key,v);
        }
        evaluate(active,true);
        for(auto &[key,v]:active)v->embedded=isfinite(v->global)&&isfinite(v->diag)&&viable(*v,v->diag);
        if(profile)cout<<"encoders "<<(initial?"initial":texture?"template":"verification")<<" "<<rows.size()<<" "<<active.size()<<endl;
    }
    void prepare(const vector<int>& ids){
        Dev mat_dev=upload(vector<float>(small_to_query.val,small_to_query.val+6));
        for(size_t start=0;start<ids.size();start+=batch){
            auto group=slice(ids,start,batch);int n=group.size();
            Dev a(n*area*2);
            for(int i=0;i<n;i++){
                int q=group[i];gray[q]=a.part(i,n);
                crop(upload(qs[q].im).p,128,128,mat_dev.p,side,gray[q].p,true);
            }
            auto f=keypoints(a);
            for(int i=0;i<n;i++)features[group[i]]={row(f.data,i,n),slice(f.ids,i*256,256)};
        }
    }
    vector<Points> sparse(const Jobs& jobs,const Dev& im){
        int n=jobs.size();
        Trio a;
        for(int k=0;k<3;k++)a[k]=stack(n,[&](int i){return features[jobs[i].q].data[k];});
        auto f=keypoints(im);auto &b=f.data;
        Dev out(n*256*256*4),index(n*257*4);
        engine(loc_run_lg(a[0].p,a[1].p,a[2].p,b[0].p,b[1].p,b[2].p,n,256,256,out.p,stream));
        kernel("al_nn_mutual",n,256,out.p,index.p,256);
        auto pairs=index.read<int>();
        vector<Points> points(n);
        for(int i=0;i<n;i++){
            auto p=pairs.data()+257*i;auto &x=features[jobs[i].q].ids;
            for(int j=1;j<=p[0];j++){
                int u=x[p[j]/256],v=f.ids[i*256+p[j]%256];
                if(u>=0&&v>=0)points[i].emplace_back(u%side,u/side,v%side,v/side);
            }
        }
        return points;
    }
    void dense(const Jobs& jobs,const Dev& im,const vector<int>& ids,vector<Points>& points){
        int n=ids.size();vector<int> missing;
        for(int i:ids)if(!levels[jobs[i].q][0].p)append(missing,jobs[i].q);
        if(!missing.empty()){
            auto data=backbone(stack(missing.size(),[&](int k){return gray[missing[k]];}));
            for(size_t i=0;i<missing.size();i++)levels[missing[i]]=row(data,i,missing.size());
        }
        Trio a,b=backbone(stack(n,[&](int k){return im.part(ids[k],jobs.size());}));
        for(int r=0;r<3;r++)a[r]=stack(n,[&](int k){return levels[jobs[ids[k]].q][r];});
        engine(loc_run_dense_coarse(a[0].p,b[0].p,n,24,24,24,24,a[0].p,b[0].p,stream));
        auto corr=matches(a[0],b[0],576,256,10.f/256);
        vector<array<int,4>> rows;
        for(int i=0;i<n;i++){
            auto v=corr.data()+576*i;auto order=seq(576);
            partial_sort(order.begin(),order.begin()+128,order.end(),[&](int a,int b){return v[a][0]>v[b][0];});
            auto inside=[](int j){return j>=0&&j<576&&j%24>=2&&j%24<22&&j/24>=2&&j/24<22;};
            for(int j:first(order,128))if(v[j][0]>.2f&&isfinite(v[j][1])&&inside(j)&&inside(int(v[j][1])))rows.push_back({i,j,int(v[j][1]),0});
        }
        if(rows.empty())return;
        vector<int> active,remap(n,-1);
        for(auto &r:rows){
            if(remap[r[0]]<0){remap[r[0]]=active.size();active.push_back(r[0]);}
            r[0]=remap[r[0]];
        }
        int an=active.size();
        if(an<n){
            Trio ca,cb;
            for(int r=0;r<3;r++){
                ca[r]=stack(an,[&](int k){return a[r].part(active[k],n);});
                cb[r]=stack(an,[&](int k){return b[r].part(active[k],n);});
            }
            a=move(ca);b=move(cb);
        }
        auto pyramid=[&](Trio &t){
            Dev dst(an*area*32);engine(loc_run_dense_fpn(t[0].p,t[1].p,t[2].p,an,side,side,dst.p,stream));return dst;
        };
        Dev x=pyramid(a),y=pyramid(b),out(rows.size()*16);
        kernel("al_nn_fine",rows.size(),256,x.p,y.p,upload(rows).p,out.p,side,an);
        auto pairs=out.read<cv::Vec4f>();
        for(size_t i=0;i<rows.size();i++)points[ids[active[rows[i][0]]]].push_back(pairs[i]);
    }
    void verify(const Selected& selected,double zoom=1,bool flip=false,bool texture=false){
        using Update=pair<Key,optional<Hit>>;
        map<Key,Hit> updates;vector<Key> keys;
        future<vector<Update>> previous;
        auto merge_geo=[](Hit &dst,const Hit &src){
            if(src.matches>0&&(dst.matches==0||src.gauss>dst.gauss||(src.gauss==dst.gauss&&src.matches>dst.matches))){
                dst.matches=src.matches;dst.tight=src.tight;dst.coverage=src.coverage;
                dst.gauss=src.gauss;dst.err=src.err;dst.dense=src.dense;
            }
        };
        auto drain=[&]{
            if(!previous.valid())return;
            for(auto &[key,hit]:previous.get())if(hit){
                auto [i,j]=key;auto &q=qs[i];
                Hit *old=updates.count(key)?&updates.at(key):(q.hits.count(j)?&q.hits.at(j):nullptr);
                if(old&&old->hp>=hit->hp){
                    if(cv::norm(hit->center-old->center)<=32.0)merge_geo(*old,*hit);
                    continue;
                }
                if(old){
                    if(old->direct){hit->direct=old->direct;hit->dl1=old->dl1;hit->rim=old->rim;}
                    if(cv::norm(hit->center-old->center)<=32.0)merge_geo(*hit,*old);
                }
                if(!updates.count(key))keys.push_back(key);
                updates[key]=move(*hit);
            }
        };
        Jobs chunk;
        static thread_local Pinned roi_pin[2];
        int pin_slot=0;
        auto submit=[&]{
            int n=chunk.size();if(!n)return;
            vector<H> transforms;Dev crops(texture?0:n*area*2);
            for(auto &job:chunk)transforms.push_back(matrix(job,zoom,flip));
            vector<Points> pts(n),dense_pts(n);vector<int> retry;
            if(!texture){
                vector<float> coeffs(6*n);
                for(int i=0;i<n;i++)copy_n(transforms[i].val,6,coeffs.data()+6*i);
                Dev matrices=upload(coeffs);
                for(int i=0;i<n;i++){
                    auto &job=chunk[i];
                    crop(job.pixels.p,job.box.width,job.box.height,matrices.p+6*i*sizeof(float),side,crops.part(i,n).p,true);
                }
                pts=sparse(chunk,crops);
                vector<int> need_d(n,0);
                parallel(n,[&](int i){need_d[i]=needs_dense(pts[i])?1:0;});
                for(int i=0;i<n;i++)if(need_d[i])retry.push_back(i);
                for(size_t k=0;k<retry.size();k+=dense_batch)dense(chunk,crops,slice(retry,k,dense_batch),dense_pts);
            }
            size_t total_roi_bytes=0;
            vector<size_t> roi_off(n,0);
            vector<bool> need_roi(n,false);
            for(int i=0;i<n;i++)if(texture||pts[i].size()>=5||dense_pts[i].size()>=5){
                need_roi[i]=true;roi_off[i]=total_roi_bytes;total_roi_bytes+=chunk[i].pixels.size;
            }
            int cur_slot=pin_slot;
            pin_slot^=1;
            vector<Mat> rois(n);
            if(total_roi_bytes){
                roi_pin[cur_slot].ensure(total_roi_bytes);
                unsigned char *base_p=roi_pin[cur_slot].as<unsigned char>();
                for(int i=0;i<n;i++)if(need_roi[i]){
                    auto &job=chunk[i];
                    get_gpu(base_p+roi_off[i],job.pixels.p,job.pixels.size);
                    rois[i]=Mat(job.box.size(),CV_8UC3,base_p+roi_off[i]);
                }
            }
            sync_gpu();drain();
            vector<Key> pairs;vector<Point2d> offsets;
            for(auto &job:chunk){pairs.emplace_back(job.q,job.j);offsets.push_back(job.offset());}
            previous=async(launch::async,[=]{
                vector<Update> results(n);
                parallel(n,[&](int i){
                    if(rois[i].empty())return;
                    optional<Hit> hit;
                    if(texture){
                        hit=solve(qs[pairs[i].first],rois[i],offsets[i],transforms[i],nullptr);
                    }else{
                        optional<Hit> hs=pts[i].size()>=5?solve(qs[pairs[i].first],rois[i],offsets[i],transforms[i],&pts[i]):optional<Hit>{};
                        optional<Hit> hd=dense_pts[i].size()>=5?solve(qs[pairs[i].first],rois[i],offsets[i],transforms[i],&dense_pts[i]):optional<Hit>{};
                        if(hd)hd->dense=true;
                        if(hs&&hd){
                            bool take_d=hd->hp>hs->hp;
                            hit=take_d?move(hd):move(hs);
                            const Hit &other=take_d?*hs:*hd;
                            if(cv::norm(hit->center-other.center)<=32.0&&other.matches>0
                               &&(hit->matches==0||other.gauss>hit->gauss||(other.gauss==hit->gauss&&other.matches>hit->matches))){
                                hit->matches=other.matches;hit->tight=other.tight;hit->coverage=other.coverage;
                                hit->gauss=other.gauss;hit->err=other.err;hit->dense=other.dense;
                            }
                        }else{
                            hit=hs?move(hs):move(hd);
                        }
                    }
                    results[i]={pairs[i],move(hit)};
                });
                return results;
            });
            chunk.clear();
        };
        regions(selected,[&](const Jobs& jobs){for(auto &job:jobs){chunk.push_back(job);if(chunk.size()==batch)submit();}});
        submit();drain();
        Rows rows;
        for(auto key:keys)rows.push_back({key,&updates.at(key)});
        dual(rows,false,texture);
        for(auto [i,j]:keys){auto &hit=updates.at({i,j});if(hit.embedded)qs[i].update(j,move(hit));}
    }
    void global(const vector<int>&);
    void rescue(const vector<int>&);
};
bool weak(Query& q){
    Hit *best=nullptr;double second=-1;
    for(auto &[j,h]:q.hits)if(h.embedded){
        if(!best||h.hp>=best->hp){if(best)second=best->hp;best=&h;}
        else second=max(second,h.hp);
    }
    if(!best)return true;
    double hp=best->hp,d=best->diag;int n=best->matches;
    if(best->valid<.45||(hp<.78&&second>=hp-.025&&d<.62))return true;
    return !((hp>=.68&&d>=.44&&n>=8)||(hp>=.52&&d>=.52&&n>=10)||(d>=.58&&n>=14)||
             (d>=.70&&n>=10)||(hp>=.80&&d>=.36&&n>=6)||(hp>=.62&&d>=.52&&hp-second>=.04));
}
bool lock_embedding(Query &q){
    if(q.ranking.empty())return false;
    int j=q.ranking.front();auto &a=q.hits.at(j);
    if(!a.embedded||a.valid<.82||q.intra(j)<.08)return false;
    double hp=0,diag=0,l1=999;
    for(int k:q.ranking)if(k!=j){
        auto &p=q.hits.at(k);hp=max(hp,p.eff());if(p.embedded)diag=max(diag,p.diag);l1=min(l1,p.l1);
    }
    double h=a.eff(),dh=h-hp,dd=a.diag-diag,dl=l1-a.l1;
    // Only an exact dual match can lock across an unresolved scan edge.
    if(a.direct>=.985&&a.l1<=1.5&&a.block>=.88&&a.valid>=.88&&h>=.965&&a.diag>=.965&&dh>=.025&&dd>=.015&&dl>=1.2)return true;
    if(!q.scan_clear())return false;
    if(!q.hits.count(q.raw.front()))return false;
    auto &first=q.hits.at(q.raw.front());
    bool safe=q.peak(j)[0]>=q.best()-.04||(first.eff()<.35&&(first.embedded?first.diag<.72:first.eff()<.20));
    if(safe&&((a.valid>=.85&&h>=.88&&a.diag>=.88&&a.block>=.50&&dh>=.18&&dd>=.12)
        ||(h>=.91&&a.diag>=.90&&a.block>=.75&&a.l1<=3.5&&dh>=.15&&dd>=.10)))return true;
    double margin=q.score-(q.ranking.size()>1?q.hits.at(q.ranking[1]).score:-1);
    return a.block>=.72&&((h>=.992&&a.l1<=1.2&&a.diag>=.990&&dh>=.010&&dd>=.008&&dl>=.8)
        ||(a.direct>=.995&&a.l1<=1.&&a.diag>=.990&&a.block>=.90&&dh>=.005&&dd>=.012&&dl>=.5)
        ||(h>=.93&&a.diag>=.90&&a.l1<=3.5&&margin>=3.&&dh>=.045&&dd>=.030&&dl>=.5));
}
optional<Point2d> exact(const Mat &roi,Point2d offset,const Mat& query){
    for(int dy=0;dy<3;dy++)for(int dx=0;dx<3;dx++){
        int h=(roi.rows-dy)/3,w=(roi.cols-dx)/3;if(min(h,w)<128)continue;
        Mat src=roi(Rect(dx,dy,w*3,h*3)),reduced=resize_to(src,w,h);
        for(int pass=0;pass<2;pass++){
            if(pass)for(int y=0;y<h;y++)for(int x=0;x<w;x++)reduced.at<cv::Vec3b>(y,x)=src.at<cv::Vec3b>(3*y+1,3*x+1);
            Mat sim;cv::matchTemplate(reduced,query,sim,cv::TM_SQDIFF);
            cv::Point p;cv::minMaxLoc(sim,nullptr,nullptr,&p);
            if(cv::norm(reduced(Rect(p,Size(128,128))),query,cv::NORM_INF)==0)return offset+Point2d(dx+3*p.x+192,dy+3*p.y+192);
        }
    }
    return {};
}
vector<Mat> download_batch(const Jobs& jobs){
    vector<Mat> rois(jobs.size());
    size_t total=0;
    vector<size_t> off(jobs.size());
    for(size_t i=0;i<jobs.size();i++){off[i]=total;total+=jobs[i].pixels.size;}
    if(!total)return rois;
    auto &pin=staging_d2h(total);
    unsigned char *base_p=pin.as<unsigned char>();
    for(size_t i=0;i<jobs.size();i++)get_gpu(base_p+off[i],jobs[i].pixels.p,jobs[i].pixels.size);
    sync_gpu();
    for(size_t i=0;i<jobs.size();i++){
        rois[i].create(jobs[i].box.size(),CV_8UC3);
        memcpy(rois[i].data,base_p+off[i],jobs[i].pixels.size);
    }
    return rois;
}
void exact_scale(const Selected& selected){
    regions(selected,[&](const Jobs& jobs){
        auto rois=download_batch(jobs);
        parallel(jobs.size(),[&](int i){
            auto &job=jobs[i];auto &q=qs[job.q];
            auto c=exact(rois[i],job.offset(),q.im);
            if(!c&&images[job.j].path.extension()==".png")c=exact(rgb(images[job.j].path),{},q.im);
            if(!c)return;
            auto &a=q.hits.at(job.j);
            a.center=*c;a.patch=q.im;a.transformed=false;
            a.valid=a.hp=a.global=a.diag=a.loc=a.ctr=a.rgb=a.lab=a.zn=a.block=a.direct=a.rim=1;
            a.l1=a.dl1=0;
        },6);
    });
}
void repeat(const vector<int>& pending,Matching &net);
}

void refine(const vector<int>& pending){
    Matching net;Rows rows;vector<int> remaining;
    for(int i:pending){
        auto &q=qs[i];vector<int> kept;
        for(int j:first(q.ranking,12)){
            auto &h=q.hits.at(j);
            if(h.valid>=.5&&(h.hp>=.35||(h.hp>=.20&&h.zn>=.55))){
                kept.push_back(j);rows.push_back({{i,j},&h});
            }
        }
        q.seen=kept;
    }
    net.dual(rows,true);rows.clear();mark("embed_pass");
    Selected initial,recheck,scale;
    for(int i:pending){
        auto &q=qs[i];if(lock_embedding(q)){q.lock="embed_pass";continue;}
        remaining.push_back(i);
        for(auto it=q.hits.begin();it!=q.hits.end();)if(!has(q.seen,it->first))it=q.hits.erase(it);else ++it;
        q.candidates=first(q.ranking,24);
        for(int j:q.order){if(q.candidates.size()==24)break;append(q.candidates,j);}
        double best=0;
        for(auto &[j,h]:q.hits)if(h.embedded)best=max(best,h.hp);
        for(int j:q.candidates){
            if(best>=.60&&!has(first(q.order,12),j)&&q.peak(j)[0]<q.best()-.08
                &&(!q.hits.count(j)||!q.hits.at(j).embedded||q.hits.at(j).hp<best-.15))continue;
            initial[j].push_back({i,q.peak(j)});
        }
    }
    net.prepare(remaining);net.verify(initial);
    for(int i:remaining){
        auto &q=qs[i];vector<int> group;double best=0;
        for(int j:q.candidates)if(q.hits.count(j)){
            auto &h=q.hits.at(j);if(h.embedded&&h.diag>=.60){group.push_back(j);best=max(best,h.hp);}
        }
        if(group.size()<2||best>=.985)continue;
        for(int j:group){
            auto &h=q.hits.at(j);if(h.hp<.75&&h.diag<.75)continue;
            if(q.peak(j)!=q.original[j])recheck[j].push_back({i,q.original[j]});
            if(h.hp>=.8&&h.l1<=6)scale[j].push_back({i,{1,h.center.x,h.center.y,384,0}});
        }
    }
    net.verify(recheck);exact_scale(scale);mark("match_pass");
    vector<int> tail;
    for(int i:remaining)if(weak(qs[i]))tail.push_back(i);
    if(!tail.empty())net.global(tail);
    net.rescue(remaining);
    rank_final(remaining);mark("rank");
    repeat(pending,net);mark("repeat");
    release_cache();
}

namespace {
Trio gallery(int start,int n,int size){
    Dev data(size*size*3*n);
    vector<float> coeffs(6*n,0.f);
    for(int i=0;i<n;i++){
        auto &im=images[start+i];
        coeffs[6*i]=float(double(im.sw())/size);
        coeffs[6*i+4]=float(double(im.sh())/size);
    }
    Dev mats=upload(coeffs);
    for(int i=0;i<n;i++){
        auto &im=images[start+i];
        crop(im.small.p,im.sw(),im.sh(),mats.p+6*i*sizeof(float),size,data.part(i,n).p,false);
    }
    return encode(data,size);
}
void Matching::global(const vector<int>& tail){
    vector<Mat> ims;
    for(int i:tail)ims.push_back(qs[i].im);
    auto queries=encode_images(ims,196,cv::INTER_LINEAR);
    int count=images.size();
    Pinned pin_g(tail.size()*1536*sizeof(float)),pin_f(size_t(count)*1536*sizeof(float));
    get_gpu(pin_g.ptr,queries[0].p,tail.size()*1536*sizeof(float));
    constexpr int gbatch=64;
    for(int j=0;j<count;j+=gbatch){
        int n=min(gbatch,count-j);
        auto gal=gallery(j,n,196);
        get_gpu(pin_f.as<float>()+size_t(j)*1536,gal[0].p,size_t(n)*1536*sizeof(float));
    }
    sync_gpu();
    const float *g=pin_g.as<float>(),*f=pin_f.as<float>();
    vector<vector<float>> proposals(tail.size(),vector<float>(count));
    parallel(tail.size(),[&](int i){
        for(int j=0;j<count;j++)
            proposals[i][j]=inner_product(g+size_t(i)*1536,g+size_t(i+1)*1536,f+size_t(j)*1536,0.f);
    });
    mark("global_pass");Selected selected;
    for(int i=0;i<int(tail.size());i++){
        int id=tail[i];auto &q=qs[id];auto order=seq(count);
        stable_sort(order.begin(),order.end(),[&](int a,int b){return proposals[i][a]>proposals[i][b];});
        auto ids=q.candidates;
        for(int j:first(order,100))append(ids,j);
        vector<pair<double,int>> scores;
        for(size_t k=0;k<ids.size();k+=batch){
            auto js=slice(ids,k,batch);int n=js.size();
            Dev data(n*196*196*3);
            vector<float> coeffs(6*n,0.f);
            for(int t=0;t<n;t++){
                int j=js[t];auto p=q.peak(j);double s=p[3]/(196*8);
                coeffs[6*t]=float(s);coeffs[6*t+2]=float(p[1]/8-98*s);
                coeffs[6*t+4]=float(s);coeffs[6*t+5]=float(p[2]/8-98*s);
            }
            Dev mats=upload(coeffs);
            for(int t=0;t<n;t++){
                int j=js[t];auto &im=images[j];
                crop(im.small.p,im.sw(),im.sh(),mats.p+6*t*sizeof(float),196,data.part(t,n).p,false);
            }
            auto repeated=stack(n,[&](int){return queries[1].part(i,tail.size());});
            auto corr=matches(repeated,encode(data,196)[1],196,768,20);
            for(int t=0;t<n;t++){
                vector<float> vals;int hits=0;
                for(int u=0;u<196;u++){float v=corr[t*196+u][0];vals.push_back(v);hits+=v>.20f;}
                partial_sort(vals.begin(),vals.begin()+26,vals.end(),greater<float>());
                double score=accumulate(vals.begin(),vals.begin()+26,0.)/26;
                scores.push_back({score,js[t]});
                if(score>.05)q.coarse[js[t]]={score,hits};
            }
        }
        stable_sort(scores.begin(),scores.end(),[](auto &a,auto &b){return a.first>b.first;});
        q.candidates=first(q.candidates,6);
        for(auto [s,j]:scores){if(q.candidates.size()==24)break;append(q.candidates,j);}
        for(int j:q.candidates){
            auto p=q.peak(j);
            if(q.hits.count(j)&&q.hits.at(j).embedded){auto c=q.hits.at(j).center;p[1]=c.x;p[2]=c.y;}
            selected[j].push_back({id,p});
        }
    }
    mark("refine_pass");verify(selected,1.25);mark("zoom_pass");
}
void prep_texture(const vector<int>& ids){
    vector<int> missing;
    for(int j:ids)if(images[j].texture.empty())missing.push_back(j);
    for(size_t k=0;k<missing.size();k+=32){
        auto group=slice(missing,k,32);
        size_t total=0;
        vector<size_t> off(group.size());
        for(size_t i=0;i<group.size();i++){off[i]=total;total+=images[group[i]].small.size;}
        auto &pin=staging_d2h(total);
        unsigned char *base_p=pin.as<unsigned char>();
        for(size_t i=0;i<group.size();i++){
            auto &im=images[group[i]];
            get_gpu(base_p+off[i],im.small.p,im.small.size);
        }
        sync_gpu();
        parallel(group.size(),[&](int i){
            auto &im=images[group[i]];
            Mat src(im.sh(),im.sw(),CV_8UC3,base_p+off[i]);
            im.texture=hp2(src);
        });
    }
}
static int next_pow2(int v){int p=64;while(p<v)p<<=1;return p;}
vector<int> screen_texture_gpu(const vector<int>& ids,const vector<Plane>& templates,size_t keep_k){
    int nt=templates.size();
    vector<float> scores(ids.size(),-INFINITY);
    map<pair<int,int>,vector<int>> groups;
    for(int idx=0;idx<int(ids.size());idx++){
        auto &im=images[ids[idx]];
        int sw=im.sw(),sh=im.sh();
        if(!im.small.p||sw>2048||sh>2048){scores[idx]=INFINITY;continue;}
        groups[{sw,sh}].push_back(idx);
    }
    vector<int> tw(nt),th(nt),tconst(nt);
    vector<vector<float>> tnorm(nt);
    for(int t=0;t<nt;t++){
        tw[t]=templates[t].w;th[t]=templates[t].h;
        int n=tw[t]*th[t];
        const float *p=templates[t].data;
        double sum=0;for(int k=0;k<n;k++)sum+=p[k];
        double mu=sum/n,sq=0;
        for(int k=0;k<n;k++){double d=p[k]-mu;sq+=d*d;}
        double norm=sqrt(sq);
        tconst[t]=norm<=1e-6;
        tnorm[t].resize(n);
        if(!tconst[t]){double inv=1.0/norm;for(int k=0;k<n;k++)tnorm[t][k]=float((p[k]-mu)*inv);}
    }
    for(auto &[dims,grp]:groups){
        auto [sw,sh]=dims;
        int fw=next_pow2(sw),fh=next_pow2(sh);
        int logw=__builtin_ctz(fw),logh=__builtin_ctz(fh);
        size_t plane=size_t(fw)*fh;
        vector<float> tpad(size_t(nt)*plane*2,0.f);
        for(int t=0;t<nt;t++){
            if(tconst[t])continue;
            float *dst=tpad.data()+size_t(t)*plane*2;
            for(int y=0;y<th[t];y++)for(int x=0;x<tw[t];x++)dst[(size_t(y)*fw+x)*2]=tnorm[t][y*tw[t]+x];
        }
        auto fft_name=[](int n){return n<=512?"al_tex_fft_rows_512":(n<=1024?"al_tex_fft_rows_1024":"al_tex_fft_rows");};
        Dev ft_tmp=upload(tpad),ft_all(size_t(nt)*plane*8);
        kernel(fft_name(fw),nt*fh,256,ft_tmp.p,fw,logw,0);
        kernel("al_tex_transpose",{(fw+31)/32,(fh+31)/32,nt},{32,32,1},ft_tmp.p,ft_all.p,nt,fh,fw);
        kernel(fft_name(fh),nt*fw,256,ft_all.p,fh,logh,0);
        ft_tmp={};
        constexpr int tb=32;
        Pinned pin(grp.size()*sizeof(float));
        size_t img_bytes=size_t(sw)*sh*3,hp_bytes=size_t(sw)*sh*4,int_bytes=size_t(sw+1)*(sh+1)*8;
        Dev rgb(tb*img_bytes),gr(tb*hp_bytes),tmp(tb*hp_bytes),hp(tb*hp_bytes);
        Dev s1(tb*int_bytes),s2(tb*int_bytes),fft_a(tb*plane*8),fi(tb*plane*8),z_buf(tb*plane*8),best_b(tb*4);
        for(size_t pos=0;pos<grp.size();pos+=tb){
            int b=min<int>(tb,grp.size()-pos);
            for(int k=0;k<b;k++)copy_gpu(rgb.p+k*img_bytes,images[ids[grp[pos+k]]].small.p,img_bytes);
            kernel("al_tex_hp2_h",{(sw+15)/16,(sh+15)/16,b},{16,16,1},rgb.p,gr.p,tmp.p,b,sh,sw);
            kernel("al_tex_hp2_v",{(fw+15)/16,(fh+15)/16,b},{16,16,1},gr.p,tmp.p,hp.p,fft_a.p,b,sh,sw,fh,fw);
            kernel("al_tex_integral_rows",blocks(b*sh),256,hp.p,s1.p,s2.p,b,sh,sw);
            kernel("al_tex_integral_cols",blocks(b*(sw+1)),256,s1.p,s2.p,b,sh,sw);
            kernel(fft_name(fw),b*fh,256,fft_a.p,fw,logw,0);
            kernel("al_tex_transpose",{(fw+31)/32,(fh+31)/32,b},{32,32,1},fft_a.p,fi.p,b,fh,fw);
            kernel(fft_name(fh),b*fw,256,fi.p,fh,logh,0);
            check(cuMemsetD32Async(best_b.p,0xff800000u,b,stream));
            for(int t=0;t<nt;t+=2){
                int has1=(t+1<nt)?1:0;
                P ft0=ft_all.p+size_t(t)*plane*8;
                P ft1=has1?(ft_all.p+size_t(t+1)*plane*8):P(0);
                kernel("al_tex_mul_pack",blocks(int(size_t(b)*plane)),256,fi.p,ft0,ft1,z_buf.p,b,int(plane));
                kernel(fft_name(fh),b*fw,256,z_buf.p,fh,logh,1);
                kernel("al_tex_transpose",{(fh+31)/32,(fw+31)/32,b},{32,32,1},z_buf.p,fft_a.p,b,fw,fh);
                kernel(fft_name(fw),b*fh,256,fft_a.p,fw,logw,1);
                kernel("al_tex_score_max",{b,has1?2:1},256,fft_a.p,s1.p,s2.p,best_b.p,
                       b,sh,sw,fh,fw,tw[t],th[t],tconst[t],has1?tw[t+1]:0,has1?th[t+1]:0,has1?tconst[t+1]:0,has1);
            }
            get_gpu(pin.as<float>()+pos,best_b.p,b*sizeof(float));
        }
        sync_gpu();
        const float *res=pin.as<float>();
        for(size_t k=0;k<grp.size();k++)scores[grp[k]]=res[k];
    }
    auto order=seq(ids.size());
    stable_sort(order.begin(),order.end(),[&](int a,int b){return scores[a]>scores[b];});
    vector<int> shortlist;
    for(int idx:first(order,keep_k))shortlist.push_back(ids[idx]);
    return shortlist;
}
using Peaks=vector<pair<Peak,int>>;
Peaks search_texture(int i,const vector<int>& ids,int count,bool reduced=false){
    vector<Mat> bank;vector<Plane> templates;
    for(int size:{41,44,48,53,56}){
        if(reduced&&(size==44||size==53))continue;
        Mat base=hp2(resize_to(qs[i].im,size,size));
        for(int angle:{-7,0,7}){
            if(reduced&&angle)continue;
            bank.push_back(rotate_at(base,angle,cv::BORDER_CONSTANT));
            templates.push_back({bank.back().ptr<float>(),size,size,angle});
        }
    }
    vector<int> shortlist=(count==1&&ids.size()>36)?screen_texture_gpu(ids,templates,36):ids;
    prep_texture(shortlist);
    vector<Peaks> found(shortlist.size());
    parallel(shortlist.size(),[&](int k){
        auto &im=images[shortlist[k]].texture;
        Plane src{im.ptr<float>(),im.rows,im.cols,0};
        vector<Peak> out(templates.size()*count,Peak{-INFINITY,0,0,0,0});
        engine(loc_search(&src,1,templates.data(),templates.size(),count,out.data()));
        for(auto &p:out){
            if(!isfinite(p[0]))break;
            found[k].push_back({p,shortlist[k]});
            if(count==1)break;
        }
    });
    Peaks result;
    for(auto &v:found)result.insert(result.end(),v.begin(),v.end());
    stable_sort(result.begin(),result.end(),[](auto&a,auto&b){return a.first[0]>b.first[0];});
    return result;
}
Peak peak_at(const Mat& im,const Mat& templ,double scale,int angle){
    if(im.rows<templ.rows||im.cols<templ.cols)return {-INFINITY,0,0,0,0};
    Mat sim;cv::matchTemplate(im,templ,sim,cv::TM_CCOEFF_NORMED);
    double best;cv::Point p;cv::minMaxLoc(sim,nullptr,&best,nullptr,&p);
    return {best,(p.x+.5*templ.cols)*scale,(p.y+.5*templ.rows)*scale,templ.cols*scale,double(angle)};
}
vector<Dev> pooled_grids(const vector<int>& hard){
    vector<Mat> data;
    for(int i:hard)data.push_back(qs[i].im);
    auto grid=encode_images(data,224)[1].read<cv::float16_t>();
    vector<Dev> results;
    for(int k=2;k<=6;k++){
        vector<cv::float16_t> out(hard.size()*8*k*k*768);
        parallel(hard.size()*k*k,[&](int index){
            int q=index/(k*k),x=index%k,y=index/k%k;
            array<float,768> v{};
            for(int a=y*16/k;a<((y+1)*16+k-1)/k;a++)for(int b=x*16/k;b<((x+1)*16+k-1)/k;b++){
                auto src=grid.data()+((q*16+a)*16+b)*768;
                for(int t=0;t<768;t++)v[t]+=float(src[t]);
            }
            float norm=max(1e-6f,sqrt(inner_product(v.begin(),v.end(),v.begin(),0.f)));
            for(int flip=0;flip<2;flip++){
                int a=flip?k-1-x:x,b=y;
                for(int r=0;r<4;r++){
                    auto dst=out.data()+(((q*8+flip*4+r)*k+b)*k+a)*768;
                    for(int t=0;t<768;t++)dst[t]=cv::float16_t(v[t]/norm);
                    int c=a;a=k-1-b;b=c;
                }
            }
        });
        results.push_back(upload(out));
    }
    return results;
}
void Matching::rescue(const vector<int>& remaining){
    vector<int> unresolved;
    for(int i:remaining)if(weak(qs[i]))unresolved.push_back(i);
    map<int,vector<int>> initial,extra;
    for(int i:unresolved){
        auto &ids=initial[i];ids=qs[i].candidates;
        for(int j:first(qs[i].order,128))append(ids,j);
    }
    auto templates=[&](const map<int,vector<int>>& lists){
        Selected selected;
        for(auto &[i,ids]:lists){
            auto &q=qs[i];
            vector<int> order;
            for(auto &[p,j]:first(search_texture(i,ids,1),24)){
                selected[j].push_back({i,p});order.push_back(j);
                if(!q.hits.count(j)||!q.hits.at(j).embedded)copy(p.begin()+1,p.end(),q.peak(j).begin()+1);
            }
            for(int j:q.candidates)append(order,j);
            q.candidates=move(order);
        }
        verify(selected,1,false,true);
    };
    if(!initial.empty()){
        templates(initial);mark("fallback_pass");
        for(auto &[i,ids]:initial)if(weak(qs[i])){
            vector<int> others;
            for(int j:seq(images.size()))if(!has(ids,j))others.push_back(j);
            for(auto &[p,j]:first(search_texture(i,others,1,true),24))extra[i].push_back(j);
        }
        if(!extra.empty()){templates(extra);mark("full_gallery_rescue");}
    }
    vector<int> hard;
    for(int i:unresolved)if(weak(qs[i]))hard.push_back(i);
    if(!hard.empty()){
        auto banks=pooled_grids(hard);
        using Match=tuple<Peak,int,int>;
        vector<vector<Match>> found(hard.size());
        int count=images.size(),nq=hard.size();
        for(int start=0;start<count;start+=batch){
            int n=min(batch,count-start);
            auto data=gallery(start,n,364);
            Dev winners(5*n*nq*8);
            for(int k=0;k<5;k++)kernel("al_nn_gallery",{n,nq},256,banks[k].p,data[1].p,data[2].p,winners.part(k,5).p,k+2);
            auto a=winners.read<cv::Vec2f>();
            for(int row=0;row<nq;row++)for(int t=0;t<n;t++){
                int idx=row*n+t,k=0;
                for(int u=1;u<5;u++)if(a[u*n*nq+idx][0]>a[k*n*nq+idx][0])k=u;
                auto v=a[k*n*nq+idx];k+=2;
                int size=27-k,view=int(v[1])/(size*size),x=int(v[1])%size,y=int(v[1])/size%size;
                auto &im=images[start+t];
                Peak p={v[0],(x+k*.5)*im.w/26,(y+k*.5)*im.h/26,k*sqrt(double(im.w)*im.h)/26,90.*(view%4)};
                found[row].emplace_back(p,start+t,view);
            }
        }
        Selected selected[2];
        for(int row=0;row<nq;row++){
            auto &v=found[row];stable_sort(v.begin(),v.end(),[](auto&a,auto&b){return get<0>(a)[0]>get<0>(b)[0];});
            for(auto &[p,j,view]:first(v,24)){
                selected[view>=4][j].push_back({hard[row],p});append(qs[hard[row]].candidates,j);
            }
        }
        verify(selected[0]);verify(selected[1],1,true);mark("gallery_pass");
    }
    map<int,vector<int>> third;
    for(int i:hard)if(weak(qs[i]))for(int j:first(qs[i].candidates,5))third[j].push_back(i);
    vector<int> keys;
    for(auto &[j,v]:third)keys.push_back(j);
    vector<array<vector<pair<int,Peak>>,2>> found(keys.size());
    parallel(keys.size(),[&](int k){
        int j=keys[k];Mat reduced;
        cv::resize(rgb(images[j].path),reduced,{},1./3,1./3,cv::INTER_AREA);reduced=hp2(reduced);
        for(int i:third.at(j)){
            Mat base=hp2(qs[i].im);
            for(int flip=0;flip<2;flip++){
                if(flip)cv::flip(base,base,1);
                Peak best={-INFINITY,0,0,0,0};
                for(int r=0;r<4;r++){
                    auto p=peak_at(reduced,rotate90(base,r),3,90*r);
                    if(p[0]>best[0])best=p;
                }
                if(isfinite(best[0]))found[k][flip].push_back({i,best});
            }
        }
    },6);
    for(int flip=0;flip<2;flip++){
        Selected selected;
        for(size_t k=0;k<keys.size();k++)if(!found[k][flip].empty())selected[keys[k]]=found[k][flip];
        verify(selected,1,flip);
    }
    mark("template_pass");
}
void repeat(const vector<int>& pending,Matching &net){
    Selected selected;
    vector<int> ids,queries;
    for(int i:pending){
        auto &q=qs[i];if(q.ranking.empty())continue;
        int j=q.ranking[0];auto &h=q.hits[j];
        if(h.transformed&&h.hp<.992)selected[j].push_back({i,{1,h.center.x,h.center.y,q.peak(j)[3],0}});
        if(!h.direct&&h.hp<(q.intra(j)<.08?.97:.72)){queries.push_back(i);append(ids,j);}
    }
    prep_texture(ids);
    vector<Peaks> all(queries.size());
    parallel(queries.size(),[&](int t){
        int i=queries[t];auto &q=qs[i];int j=q.ranking[0];
        all[t]=search_texture(i,{j},q.intra(j)<.08?6:3);
    });
    for(size_t k=0;k<queries.size();k++){
        int i=queries[k];vector<Point2d> centers{qs[i].center};
        for(auto &[p,j]:all[k]){
            if(p[0]<max(50.,.7*all[k].front().first[0])||centers.size()>8)break;
            Point2d c(p[1],p[2]);
            if(all_of(centers.begin(),centers.end(),[&](Point2d x){return cv::norm(x-c)>40;})){
                selected[j].push_back({i,p});centers.push_back(c);
            }
        }
    }
    vector<pair<Key,Hit>> cands;
    regions(selected,[&](const Jobs &jobs){
        auto rois=download_batch(jobs);
        vector<optional<Hit>> results(jobs.size());
        parallel(jobs.size(),[&](int k){
            auto &job=jobs[k];auto &q=qs[job.q];auto &a=q.hits.at(job.j);
            auto [score,x,y,s,angle]=job.peak;Point2d c(x,y),off=job.offset();
            H m;
            if(a.transformed&&c==a.center){
                auto d=off-a.origin;
                m=(a.transform*H(1,0,d.x,0,1,d.y,0,0,1)).inv()*small_to_query;
            }else{
                auto rot=cv::getRotationMatrix2D_({95.5,95.5},angle,s/192);
                m=H(rot(0,0),rot(0,1),rot(0,2)+x-off.x-96,rot(1,0),rot(1,1),rot(1,2)+y-off.y-96,0,0,1);
            }
            results[k]=solve(q,rois[k],off,m,nullptr);
            if(angle==0&&s==384&&a.hp>=.90&&q.intra(job.j)<.08&&!(a.transformed&&c==a.center)){
                Mat quarter;cv::resize(rois[k],quarter,{},.25,.25,cv::INTER_AREA);
                auto p=peak_at(hp2(quarter),hp2(resize_to(q.im,96,96)),4,0);
                if(!isfinite(p[0]))return;
                m(0,2)+=p[1]+off.x-x;m(1,2)+=p[2]+off.y-y;
                auto alt=solve(q,rois[k],off,m,nullptr);
                if(alt&&(!results[k]||alt->hp>results[k]->hp+1e-5))results[k]=move(alt);
            }
        },12);
        for(size_t k=0;k<jobs.size();k++)if(results[k]){
            auto &job=jobs[k];auto &q=qs[job.q];auto &a=q.hits.at(job.j);
            auto &alt=*results[k];
            if(alt.hp>max(.55,a.hp+1e-5)&&alt.valid>=max(.75,a.valid-.05))
                cands.push_back({{job.q,job.j},move(alt)});
        }
    });
    if(!cands.empty()){
        Rows rows;rows.reserve(cands.size());
        for(auto &[key,h]:cands)rows.push_back({key,&h});
        net.dual(rows,false,true);
        for(auto &[key,alt]:cands){
            auto &q=qs[key.first];auto &a=q.hits.at(key.second);
            if(alt.embedded&&(!a.embedded||alt.diag>=a.diag-.03)&&alt.hp>a.hp+1e-5){
                q.center=alt.center;a.hp=alt.hp;a.diag=alt.diag;
            }
        }
    }
}
}
