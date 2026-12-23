#include "native.hpp"
#include "json.hpp"
#include <sys/file.h>
#include <fcntl.h>

using Json=nlohmann::ordered_json;
static void affinity(){
    cpu_set_t allowed;
    if(sched_getaffinity(0,sizeof(allowed),&allowed))return;
    workers=min(48,CPU_COUNT(&allowed));
    char id[32]={};
    if(cuDeviceGetPCIBusId(id,sizeof(id),0)!=CUDA_SUCCESS)return;
    string pci(id);
    transform(pci.begin(),pci.end(),pci.begin(),::tolower);
    ifstream f("/sys/bus/pci/devices/"+pci+"/local_cpulist");
    cpu_set_t local;
    CPU_ZERO(&local);
    for(int a,b;f>>a;){
        b=a;
        if(f.peek()=='-'){f.get();if(!(f>>b))return;}
        for(int i=max(0,a);i<=b&&i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&allowed))CPU_SET(i,&local);
        if(f.peek()!=',')break;
        f.get();
    }
    if(CPU_COUNT(&local)&&!sched_setaffinity(0,sizeof(local),&local))workers=min(48,CPU_COUNT(&local));
}
static string kind(const Json& q){
    string s=q.value("type","");
    s.erase(remove_if(s.begin(),s.end(),[](unsigned char c){return isspace(c);}),s.end());
    transform(s.begin(),s.end(),s.begin(),[](unsigned char c){return tolower(c);});
    return s;
}
static Json predictions(const Json& info,const Json& queries,const map<string,int>& index){
    set<string> ids,kinds;
    for(auto &q:queries){ids.insert(q.at("query_id").dump());kinds.insert(kind(q));}
    bool split=ids.size()==queries.size()&&kinds.count("retrieval")&&kinds.count("grounding");
    Json out=Json::array();
    set<int> traced;
    for(auto &row:queries){
        auto id=row.at("query_id");
        if(!ids.erase(id.dump()))continue;
        int i=index.at(row.at("image_patch").get<string>());
        Query &q=qs[i];
        auto order=first(q.ranking,50);
        for(int j:q.order){if(order.size()==50)break;append(order,j);}
        int j=order.at(0);
        auto top=info.at(j).at("image_id");
        if(profile&&!q.lock.empty()&&traced.insert(i).second)
            cout<<"lock "<<Json::array({id,q.lock,top}).dump()<<'\n';
        if(!split||kind(row)=="retrieval"){
            Json rank=Json::array();
            for(int k:order)rank.push_back(info.at(k).at("image_id"));
            out.push_back({{"query_id",id},{"type","retrieval"},{"ranking",rank}});
        }
        if(!split||kind(row)!="retrieval"){
            double w=images[j].w,h=images[j].h;
            Point2d c=q.ranking.empty()?Point2d(q.peak(j)[1],q.peak(j)[2]):q.center;
            if(!isfinite(c.x)||!isfinite(c.y))c={w/2,h/2};
            out.push_back({{"query_id",id},{"type","grounding"},{"image_id",top},{"category_id",1},
               {"score",isfinite(q.score)?q.score:0.},{"bbox",{clamp(c.x-64,0.,max(0.,w-128)),
               clamp(c.y-64,0.,max(0.,h-128)),128.,128.}}});
        }
    }
    return out;
}
static void predict(){
    fs::path root=fs::canonical(env("AERO_IN","/input_path"));
    auto path=[&](fs::path rel){
        if(rel.is_absolute())throw runtime_error("absolute input path");
        auto p=fs::canonical(root/rel);
        if(*p.lexically_relative(root).begin()=="..")throw runtime_error("input escapes root");
        return p;
    };
    auto info=Json::parse(ifstream(path("info.json"))),queries=Json::parse(ifstream(path("queries.json")));
    if(!info.is_array()||info.empty()||!queries.is_array()||queries.empty())throw runtime_error("invalid input");
    check(cuInit(0));affinity();cv::setNumThreads(1);
    map<string,int> index;
    vector<string> names;
    for(auto& q:queries){
        auto key=q.at("image_patch").get<string>();
        if(index.emplace(key,index.size()).second)names.push_back(key);
    }
    set<string> ids;
    for(auto& row:info){
        Image im{};
        im.w=row.at("width");im.h=row.at("height");im.path=row.at("file_name").get<string>();
        if(im.w<=0||im.h<=0||int64_t(im.w)*im.h>100000000||!ids.insert(row.at("image_id").dump()).second)
            throw runtime_error("invalid gallery metadata");
        images.push_back(move(im));
    }
    qs.resize(names.size());
    auto prepare=async(launch::async,[&]{
        parallel(names.size(),[&](int i){qs[i].im=resize_to(rgb(path(names[i])),128,128);},16);
        parallel(images.size(),[&](int i){images[i].path=path(fs::path("images")/images[i].path);},16);
    });
    engine(loc_init());
    check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    check(cuModuleLoad(&vision,(bin/"aero_img.cubin").c_str()));
    check(cuModuleLoad(&neural,(bin/"aero_nn.cubin").c_str()));
    CUmemoryPool pool;check(cuDeviceGetDefaultMemPool(&pool,0));
    uint64_t threshold=1024ull<<20;
    check(cuMemPoolSetAttribute(pool,CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,&threshold));
    CUcontext context;check(cuCtxGetCurrent(&context));
    auto models=async(launch::async,[context]{
        check(cuCtxSetCurrent(context));
        engine(loc_load_enc_b((bin/"m_emb.bin").c_str()));
        engine(loc_load_enc_l((bin/"m_emb2.bin").c_str()));
        engine(loc_load_kp((bin/"m_kp.bin").c_str()));
        engine(loc_load_lg((bin/"m_sp.bin").c_str()));
        engine(loc_load_dense((bin/"m_dn.bin").c_str()));
    });
    mark("init");prepare.get();mark("query_prep");
    thumbnails();
    auto pending=align_queries();
    models.get();mark("load");
    if(!pending.empty())refine(pending);
    auto result=predictions(info,queries,index);
    ofstream f;f.exceptions(ios::badbit|ios::failbit);
    f.open("/tmp/aero.json.tmp");f<<result.dump();f.close();
    fs::rename("/tmp/aero.json.tmp","/tmp/aero.json");
    mark("fusion");
    if(profile)cout<<Json({{"times",times},{"pending_b",pending.size()},{"workers",workers}}).dump()<<endl;
}
int main(int argc,char **argv){
    try{
        if(argc==2&&string(argv[1])=="--bg"){
            int fd=open("/tmp/aero.lock",O_CREAT|O_RDWR,0600);
            if(fd<0)throw runtime_error("lock unavailable");
            if(flock(fd,LOCK_EX|LOCK_NB)||fs::exists("/tmp/aero.json"))return 0;
        }
        predict();
        cout.flush();
        _exit(0);
    }catch(const exception& e){cerr<<"Inference failed: "<<e.what()<<endl;_exit(1);}
}
