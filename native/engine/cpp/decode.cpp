#include "native.hpp"
#include <fcntl.h>
#include <sys/stat.h>

namespace {
using Bytes=vector<unsigned char>;
struct Table {
    uint16_t lut[512];
    int last[18],offset[18];
    unsigned char value[256];
};
static_assert(sizeof(Table)==1424);
struct Header {
    array<Table,6> tables{};
    array<float,192> qt{};
    int pos=0;
};
bool parse(const Bytes &b,const Image &im,Header &h){
    static constexpr int zz[]={
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};
    auto word=[](const unsigned char *x){return x[0]*256+x[1];};
    if(b.size()<4||word(b.data())!=0xffd8||b.size()>=(1u<<29)-512)return false;
    array<Table,8> tabs{};
    bool present[8]={},quant[4]={},frame=false;
    float qt[4][64];
    int cid[3]={},cq[3]={};
    for(size_t i=2;i+4<=b.size();){
        if(b[i]!=255)return false;
        int m=b[i+1];if(m==255){i++;continue;}
        int len=word(&b[i+2]);
        if(len<2||i+2+len>b.size())return false;
        auto p=b.data()+i+4;
        i+=2+len;
        auto end=b.data()+i;
        if(m==0xc0||m==0xc1){
            if(len<17||p[0]!=8||word(p+1)!=im.h||word(p+3)!=im.w||p[5]!=3)return false;
            for(int c=0;c<3;c++){
                cid[c]=p[6+c*3];cq[c]=p[8+c*3];
                if(cq[c]>3||p[7+c*3]!=(c?0x11:0x22))return false;
            }
            if(cid[0]=='R'&&cid[1]=='G'&&cid[2]=='B')return false;
            frame=true;
        }else if(m==0xc4){
            while(p<end){
                if(end-p<17||(*p>>4)>1||(*p&15)>3)return false;
                int id=(*p>>4)*4+(*p&15);p++;
                int count=accumulate(p,p+16,0);
                if(count>256||end-p<16+count)return false;
                auto &t=tabs[id];t={};
                memcpy(t.value,p+16,count);
                int code=0,k=0;
                for(int l=1;l<=16;l++,code*=2){
                    int n=p[l-1];
                    t.offset[l]=k-code;t.last[l]=n?code+n-1:-1;
                    if(code+n>(1<<l))return false;
                    for(int a=0;a<n;a++,k++,code++)
                        if(l<=9)fill_n(t.lut+(code<<(9-l)),1<<(9-l),(l<<8)|t.value[k]);
                }
                present[id]=true;p+=16+count;
            }
        }else if(m==0xdb){
            while(p<end){
                int id=*p&15,step=1+(*p>>4);p++;
                if(id>3||step>2||end-p<64*step)return false;
                for(int k=0;k<64;k++,p+=step)qt[id][zz[k]]=step==1?*p:word(p);
                quant[id]=true;
            }
        }else if(m==0xda){
            if(!frame||len<12||p[0]!=3||p[7]||p[8]!=63||p[9]||i>=b.size())return false;
            for(int c=0;c<3;c++){
                int d=p[2+c*2]>>4,a=4+(p[2+c*2]&15);
                if(p[1+c*2]!=cid[c]||d>3||a>7||!present[d]||!present[a]||!quant[cq[c]])return false;
                h.tables[2*c]=tabs[d];h.tables[2*c+1]=tabs[a];
                copy_n(qt[cq[c]],64,h.qt.data()+64*c);
            }
            h.pos=i;return true;
        }else if((m==0xdd&&(len<4||word(p)))||(m==0xee&&len>=14&&!memcmp(p,"Adobe",5)&&!p[11])
                 ||(m>=0xc2&&m<=0xcf&&m!=0xc8))return false;
    }
    return false;
}
struct File {
    Bytes data;
    Header hdr;
};
vector<shared_ptr<File>> files;
shared_ptr<File> read_file(int j){
    if(files[j])return files[j];
    auto f=make_shared<File>();
    int fd=open(images[j].path.c_str(),O_RDONLY);
    if(fd<0)throw runtime_error("cannot open gallery image");
    struct stat st{};
    if(fstat(fd,&st)||st.st_size<=0||st.st_size>=(1<<29)){close(fd);throw runtime_error("gallery file size invalid");}
    size_t n=size_t(st.st_size);
    f->data.resize(n);
    size_t off=0;
    while(off<n){
        ssize_t r=read(fd,f->data.data()+off,n-off);
        if(r<=0){close(fd);throw runtime_error("short image read");}
        off+=size_t(r);
    }
    close(fd);
    images[j].file_size=n;
    parse(f->data,images[j],f->hdr);
    return f;
}
Mat decode(int j,const shared_ptr<File>& f){
    if(!f)return rgb(images[j].path);
    Mat im=cv::imdecode(f->data,cv::IMREAD_COLOR|cv::IMREAD_IGNORE_ORIENTATION);
    if(im.size()!=Size(images[j].w,images[j].h))throw runtime_error("gallery dimensions disagree");
    return color(im,cv::COLOR_BGR2RGB);
}
struct Chunk {
    vector<int> ids,sub,mcu,mx,w,h;
    vector<int64_t> starts;
    int mcus=0;
    Dev bits,offsets,sizes,tables,seg,counts,nb,dx,dm,base,qt,state,prefix,y,u,v,err;
    size_t bytes()const{
        size_t total=0;
        for(auto d:{bits,offsets,sizes,tables,seg,counts,nb,dx,dm,base,qt,state,prefix,y,u,v,err})total+=d.size;
        return total;
    }
    pair<Dev,Dev> grid(const vector<int>& slots){
        vector<int> bi,bs;
        for(int i:slots)for(int a=0;a<sub[i];a+=256){bi.push_back(i);bs.push_back(a);}
        return {upload(bi),upload(bs)};
    }
    void dc(){kernel("al_img_scan_dc_batch_3comp",{3,int(ids.size())},256,base.p,dm.p,y.p,u.p,v.p);}
    bool prepare(const vector<int>& js,const vector<shared_ptr<File>>& raw){
        vector<int64_t> ro,dst,blocks64;
        vector<int> rl,ci,local,chunks;
        vector<int> start,segs;
        vector<array<Table,6>> tabs;
        vector<array<float,192>> quant;
        size_t bytes=0,padded=0;
        int ns=0;
        for(int j:js){
            auto &f=*raw[j];auto &a=f.hdr;if(!a.pos)continue;
            int i=ids.size(),len=f.data.size()-a.pos;
            ids.push_back(j);ro.push_back(bytes);dst.push_back(padded);rl.push_back(len);
            bytes+=len;padded+=(len+47)&~15;
            start.push_back(ci.size());chunks.push_back((len+8191)/8192);
            for(int k=0;k<chunks.back();k++){ci.push_back(i);local.push_back(k);}
            segs.push_back(ns);sub.push_back((len+511)/512);ns+=sub.back();
            tabs.push_back(a.tables);quant.push_back(a.qt);
            w.push_back(images[j].w);h.push_back(images[j].h);mx.push_back((w.back()+15)/16);
            mcu.push_back(mx.back()*((h.back()+15)/16));starts.push_back(mcus);
            mcus+=mcu.back();blocks64.push_back(6ll*mcu.back());
        }
        int n=ids.size();if(!n)return false;
        static thread_local Pinned raw_pin;
        raw_pin.ensure(bytes);
        unsigned char *packed=raw_pin.as<unsigned char>();
        parallel(n,[&](int i){
            auto &f=*raw[ids[i]];
            memcpy(packed+ro[i],f.data.data()+f.hdr.pos,rl[i]);
        });
        Dev src(bytes);src.put(packed);
        bits=Dev(padded);offsets=upload(dst);sizes=Dev(4*n,true);err=Dev(4*n,true);
        int total=ci.size();
        Dev a=upload(ro),b=upload(rl),c=upload(ci),d=upload(local),keep(4*total),stop(4*total),out(4*total),end(4*n,true);
        kernel("al_img_unstuff_count_chunks",total,256,src.p,a.p,b.p,c.p,d.p,keep.p,stop.p);
        kernel("al_img_unstuff_prefix_imgs",n,256,src.p,bits.p,a.p,b.p,offsets.p,upload(start).p,upload(chunks).p,
               keep.p,stop.p,out.p,end.p,sizes.p,err.p);
        kernel("al_img_unstuff_scatter_chunks",total,256,src.p,bits.p,a.p,b.p,offsets.p,end.p,c.p,d.p,out.p,err.p);
        auto [bi,bs]=grid(seq(n));int ng=bi.size/4;
        tables=upload(tabs);seg=upload(segs);counts=Dev(n*4);
        kernel("al_img_segments",blocks(n),256,sizes.p,counts.p,n);
        state=Dev(ns*12);prefix=Dev(ns*8);
        Dev ext(ns*12),cnt(ns*4),active(ns),changed(4,true);
        kernel("al_img_init_batch_420",ng,256,bi.p,bs.p,seg.p,counts.p,state.p,active.p);
        for(int i=0;i<32;i++){
            bool test=i==2||i==5||i==10||i==18||i==31;
            if(test)check(cuMemsetD32Async(changed.p,0,1,stream));
            kernel("al_img_sync_batch_420",ng,256,bits.p,offsets.p,sizes.p,tables.p,bi.p,bs.p,seg.p,counts.p,state.p,ext.p,cnt.p,active.p);
            kernel("al_img_link_batch_420",ng,256,bi.p,bs.p,seg.p,counts.p,state.p,ext.p,active.p,changed.p);
            if(test&&!changed.read<int>()[0])break;
            if(i==31)return false;
        }
        kernel("al_img_scan_cnt_batch_420",n,256,seg.p,counts.p,cnt.p,prefix.p);
        nb=upload(blocks64);dx=upload(mx);dm=upload(mcu);base=upload(starts);qt=upload(quant);
        y=Dev(16*mcus,true);u=Dev(4*mcus,true);v=Dev(4*mcus,true);
        return true;
    }
    vector<int> status(const Dev &done){
        size_t n=ids.size(),bytes=n*sizeof(int);
        auto &pin=staging_d2h(bytes*2);
        int *buf=pin.as<int>();
        get_gpu(buf,err.p,bytes);
        get_gpu(buf+n,done.p,bytes);
        sync_gpu();
        vector<int> ok(n);
        for(size_t i=0;i<n;i++)ok[i]=buf[n+i]&&!buf[i];
        return ok;
    }
    vector<int> thumb(){
        int n=ids.size();auto [bi,bs]=grid(seq(n));
        Dev zero(n*8,true),ac(mcus*12,true),done(n*4,true);
        kernel("al_img_decode_batch_420",bi.size/4,256,bits.p,offsets.p,sizes.p,tables.p,bi.p,bs.p,seg.p,counts.p,
               nb.p,dx.p,zero.p,zero.p,zero.p,zero.p,zero.p,base.p,state.p,prefix.p,2,qt.p,ac.p,y.p,u.p,v.p,err.p,done.p);
        dc();
        vector<int> sw,sh;vector<int64_t> off;size_t bytes=0;
        for(int j:ids){
            auto &im=images[j];sw.push_back(im.sw());sh.push_back(im.sh());off.push_back(bytes);
            bytes+=(3*im.sw()*im.sh()+15)&~15;
        }
        Dev pixels(bytes);
        kernel("al_img_dc_to_rgb8_batch_420",{(*max_element(sw.begin(),sw.end())+15)/16,(*max_element(sh.begin(),sh.end())+15)/16,n},
               {16,16},y.p,u.p,v.p,ac.p,qt.p,base.p,dx.p,upload(sw).p,upload(sh).p,upload(off).p,pixels.p);
        auto ok=status(done);
        for(int i=0;i<n;i++)if(ok[i])images[ids[i]].small=pixels.view(off[i],3*sw[i]*sh[i]);
        return ok;
    }
    struct CropTask {
        Chunk *chunk;
        Dev done,pixels;
        vector<int> idx,rw,rh;
        vector<int64_t> offsets_rgb;
        vector<Job*> rows;
    };
    optional<CropTask> crop_launch(const vector<int>& indices,map<int,Jobs>& pending,bool cached){
        int n=ids.size();
        vector<int> idx,x,yy,rw,rh,rm_img,rm_mx0,rm_my0,rm_bmx,rm_bmy;
        vector<int64_t> offsets_rgb;
        vector<Job*> rows;
        size_t bytes=0;
        int64_t max_total=0,sum_mcus=0;
        int max_blk=0;
        for(int i:indices){
            sum_mcus+=mcu[i];
            for(auto &job:pending.at(ids[i])){
                auto r=job.box;
                idx.push_back(i);x.push_back(r.x);yy.push_back(r.y);rw.push_back(r.width);rh.push_back(r.height);
                offsets_rgb.push_back(bytes);bytes+=(size_t(r.area())*3+15)&~size_t(15);rows.push_back(&job);
                int my0=max(0,r.y/16-1),my1=min(mcu[i]/mx[i],(r.br().y+15)/16+1);
                int mx0=max(0,r.x/16-1),mx1=min(mx[i],(r.br().x+15)/16+1);
                int bmx=mx1-mx0,bmy=my1-my0;
                if(bmx>0&&bmy>0){
                    rm_img.push_back(i);rm_mx0.push_back(mx0);rm_my0.push_back(my0);
                    rm_bmx.push_back(bmx);rm_bmy.push_back(bmy);
                    max_blk=max(max_blk,bmx*bmy);
                    max_total+=int64_t(bmx)*bmy;
                }
            }
        }
        int total=int(min(max_total,sum_mcus));
        if(!total)return {};
        Dev mask(size_t(mcus)*4),counter(4,true),si(size_t(total)*4),sm(size_t(total)*4);
        if(int(indices.size())==n){
            check(cuMemsetD32Async(mask.p,0xffffffffu,mcus,stream));
        }else{
            for(int i:indices)check(cuMemsetD32Async(mask.p+size_t(starts[i])*4,0xffffffffu,mcu[i],stream));
        }
        check(cuMemsetD32Async(si.p,0xffffffffu,total,stream));
        kernel("al_img_mark_roi_mcus",{blocks(max_blk),int(rm_img.size())},256,
               upload(rm_img).p,upload(rm_mx0).p,upload(rm_my0).p,upload(rm_bmx).p,upload(rm_bmy).p,
               base.p,dx.p,mask.p,counter.p,si.p,sm.p);
        if(total>32768){
            total=counter.read<int>()[0];
            if(!total)return {};
        }
        Dev coef(size_t(total)*768ull,true),done(n*4,true);
        auto [bi,bs]=grid(indices);
        kernel("al_img_decode_batch_420_slots",bi.size/4,256,bits.p,offsets.p,sizes.p,tables.p,bi.p,bs.p,seg.p,counts.p,
               nb.p,base.p,mask.p,state.p,prefix.p,coef.p,cached?P(0):y.p,cached?P(0):u.p,cached?P(0):v.p,err.p,done.p);
        if(!cached)dc();
        Dev a(size_t(total)*256),b(size_t(total)*64),c(size_t(total)*64),pixels(bytes);
        kernel("al_img_idct_slots_420",(total*6+127)/128,128,coef.p,y.p,u.p,v.p,qt.p,base.p,si.p,sm.p,total,a.p,b.p,c.p);
        kernel("al_img_ycbcr_to_rgb_multi_roi",{(*max_element(rw.begin(),rw.end())+15)/16,(*max_element(rh.begin(),rh.end())+15)/16,int(rows.size())},
               {16,16},a.p,b.p,c.p,mask.p,pixels.p,base.p,dx.p,upload(w).p,upload(h).p,upload(idx).p,
               upload(x).p,upload(yy).p,upload(rw).p,upload(rh).p,upload(offsets_rgb).p);
        return CropTask{this,move(done),move(pixels),move(idx),move(rw),move(rh),move(offsets_rgb),move(rows)};
    }
    static void crop_finish(vector<CropTask>& tasks){
        size_t total_ints=0;
        for(auto &t:tasks)total_ints+=t.chunk->ids.size()*2;
        if(!total_ints)return;
        auto &pin=staging_d2h(total_ints*sizeof(int));
        int *buf=pin.as<int>();
        size_t off=0;
        for(auto &t:tasks){
            size_t cn=t.chunk->ids.size();
            get_gpu(buf+off,t.chunk->err.p,cn*sizeof(int));
            get_gpu(buf+off+cn,t.done.p,cn*sizeof(int));
            off+=cn*2;
        }
        sync_gpu();
        off=0;
        for(auto &t:tasks){
            size_t cn=t.chunk->ids.size();
            const int *ep=buf+off,*dp=buf+off+cn;
            for(size_t k=0;k<t.rows.size();k++){
                int ci=t.idx[k];
                if(dp[ci]&&!ep[ci])t.rows[k]->pixels=t.pixels.view(t.offsets_rgb[k],size_t(t.rw[k])*t.rh[k]*3ull);
            }
            off+=cn*2;
        }
    }
};
vector<pair<shared_ptr<Chunk>,int>> cache;
}
void thumbnails(){
    int n=images.size();
    cache.resize(n);files.resize(n);
    for(auto &q:qs)q.peaks.resize(n);
    size_t free,total;check(cuMemGetInfo(&free,&total));
    bool large=free>=(16ull<<30)||getenv("AERO_LARGE");
    size_t budget=min((large?7500ull:1900ull)<<20,static_cast<unsigned long long>(free)*2/5);
    if(getenv("AERO_CACHE_MB"))budget=min(budget,size_t(stoul(getenv("AERO_CACHE_MB")))<<20);
    size_t used=0,host=0;
    vector<int> all=seq(n),queries=seq(qs.size());
    S scan_stream=stream,decode_stream;check(cuStreamCreate(&decode_stream,CU_STREAM_NON_BLOCKING));
    CUevent ready;check(cuEventCreate(&ready,CU_EVENT_DISABLE_TIMING));
    vector<Mat> staging;
    vector<shared_ptr<File>> raw(n);
    auto fetch=[&](int start){
        return async(launch::async,[&,start]{parallel(min(24,n-start),[&](int k){raw[start+k]=read_file(start+k);},16);});
    };
    future<void> qf[2];
    qf[0]=fetch(0);
    if(24<n)qf[1]=fetch(24);
    for(int start=0,qi=0;start<n;start+=24,qi^=1){
        auto js=slice(all,start,24);qf[qi].get();
        if(start+48<n)qf[qi]=fetch(start+48);
        stream=decode_stream;
        auto chunk=make_shared<Chunk>();
        if(chunk->prepare(js,raw)){
            auto ok=chunk->thumb();
            if(used+chunk->bytes()<=budget){
                used+=chunk->bytes();
                for(size_t i=0;i<ok.size();i++)if(ok[i])cache[chunk->ids[i]]={chunk,int(i)};
            }
        }
        vector<Mat> fallback(js.size());
        parallel(js.size(),[&](int i){
            int j=js[i];auto &im=images[j];
            if(!im.small.p)fallback[i]=resize_to(decode(j,raw[j]),im.sw(),im.sh());
        },6);
        if(!staging.empty()){
            check(cuEventSynchronize(ready));
            staging.clear();
        }
        for(size_t i=0;i<js.size();i++){
            int j=js[i];
            if(!fallback[i].empty()){
                images[j].small=upload(fallback[i]);
                staging.push_back(move(fallback[i]));
            }
            if(!cache[j].first&&host+raw[j]->data.size()<=512ull<<20){files[j]=raw[j];host+=raw[j]->data.size();}
            raw[j].reset();
        }
        // Image views own the decoded pixels. Only the scan stream uses the GEMM handle.
        check(cuEventRecord(ready,decode_stream));
        stream=scan_stream;
        check(cuStreamWaitEvent(stream,ready,0));
        scan(queries,false,start,start+js.size());
    }
    sync_gpu();
    check(cuEventDestroy(ready));
    if(profile)cout<<"JPEG cache "<<(used>>20)<<" MiB, large "<<large<<endl;
    mark("jpeg_pass_a");
}
void release_cache(){cache.clear();files.clear();}
void regions(const Selected &selected,const function<void(const Jobs&)>& consume){
    int limit=0;
    for(auto &[j,v]:selected)limit=max(limit,int(v.size()));
    vector<shared_ptr<File>> raw(images.size());
    for(int begin=0;begin<limit;begin+=96){
        map<int,Jobs> pending;
        int count=0;
        auto flush=[&]{
            if(pending.empty())return;
            vector<int> missing;
            vector<pair<Chunk*,vector<int>>> groups;
            for(auto &[j,jobs]:pending){
                auto [chunk,index]=cache[j];
                if(!chunk){missing.push_back(j);continue;}
                if(groups.empty()||groups.back().first!=chunk.get())groups.push_back({chunk.get(),{}});
                groups.back().second.push_back(index);
            }
            auto reads=async(launch::async,[&]{parallel(missing.size(),[&](int i){int j=missing[i];raw[j]=read_file(j);},16);});
            vector<Chunk::CropTask> tasks;
            tasks.reserve(groups.size()+1);
            for(auto &[chunk,ids]:groups){
                if(auto t=chunk->crop_launch(ids,pending,true))tasks.push_back(move(*t));
            }
            reads.get();
            Chunk uncached;
            if(!missing.empty()&&uncached.prepare(missing,raw)){
                if(auto t=uncached.crop_launch(seq(uncached.ids.size()),pending,false))tasks.push_back(move(*t));
            }
            Chunk::crop_finish(tasks);
            vector<int> fallback;
            for(auto &[j,v]:pending)if(!v.front().pixels.p)fallback.push_back(j);
            vector<vector<Mat>> crops(fallback.size());
            parallel(fallback.size(),[&](int i){
                int j=fallback[i];Mat full=decode(j,raw[j]);
                for(auto &job:pending.at(j))crops[i].push_back(full(job.box).clone());
            },6);
            for(size_t i=0;i<fallback.size();i++){
                auto &jobs=pending.at(fallback[i]);
                for(size_t k=0;k<jobs.size();k++)jobs[k].pixels=upload(crops[i][k]);
            }
            Jobs jobs;
            for(auto &[j,v]:pending){
                jobs.insert(jobs.end(),v.begin(),v.end());raw[j].reset();
            }
            consume(jobs);pending.clear();count=0;
        };
        for(auto &[j,items]:selected){
            if(int(items.size())<=begin)continue;
            int end=min(int(items.size()),begin+96);
            if(pending.size()==40||count+end-begin>96)flush();
            auto &im=images[j];
            for(int k=begin;k<end;k++){
                auto [q,p]=items[k];auto [score,x,y,scale,angle]=p;
                if(!(x>=0&&x<im.w&&y>=0&&y<im.h&&scale>0&&scale<=2*max(im.w,im.h)&&isfinite(angle)&&isfinite(score)))continue;
                int r=max(340.,.92*scale);
                Rect box=Rect(int(x)-r,int(y)-r,2*r,2*r)&Rect(0,0,im.w,im.h);
                pending[j].push_back({q,j,p,box,{}});count++;
            }
        }
        flush();
    }
}
