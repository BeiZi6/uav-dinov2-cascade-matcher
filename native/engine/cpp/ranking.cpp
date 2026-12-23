#include "native.hpp"
void burst(const Mat&,const vector<Hit*>&);
static double composite(const Hit& a){return (.4*a.global+.6*a.diag)*(.3+.7*a.valid);}
static double snr(double v,double base,double cap=.992,double maxval=4.2){
    if(v<=base)return 0;
    return maxval*tanh(log((1-base)/(1-min(v,cap)))/maxval);
}
static double pos(double a){return max(0.,a);}
void rank_group(Query& q,bool final,const vector<double>& hub){
    auto &ids=q.ranking;ids.clear();
    vector<Hit*> pixels;
    vector<pair<double,int>> strong;
    for(int j:q.seen){
        auto &v=q.hits.at(j);
        if(final&&!v.embedded)continue;
        v.diff=0;
        if(v.valid>=.45&&!v.patch.empty()&&(!final||(v.inliers()>=10&&v.eff()>=.72))){
            strong.emplace_back(v.eff(),j);
            if(!final)ids.push_back(j);
        }
    }
    if(final){
        vector<int> all;
        for(int j:q.seen)if(q.hits.at(j).embedded)all.push_back(j);
        stable_sort(all.begin(),all.end(),[&](int a,int b){return q.hits.at(a).hp>q.hits.at(b).hp;});
        for(int j:q.candidates)append(all,j);
        vector<bool> used(images.size());
        for(int j:all)used[j]=true;
        for(int j:q.order)if(!used[j])all.push_back(j);
        q.order=move(all);ids=first(q.order,24);
    }
    if(ids.empty())return;
    if(!strong.empty()){
        stable_sort(strong.begin(),strong.end(),[](auto a,auto b){
            return a.first!=b.first?a.first>b.first:a.second<b.second;
        });
        for(auto [hp,j]:strong)if(hp>=strong[0].first-.08)pixels.push_back(&q.hits.at(j));
        if(pixels.size()==1&&strong.size()>1&&strong[1].first>=strong[0].first-.15)pixels.push_back(&q.hits.at(strong[1].second));
    }
    burst(q.im,pixels);
    Hit empty;
    auto get=[&](int j)->Hit&{auto i=q.hits.find(j);return i!=q.hits.end()&&(!final||i->second.embedded)?i->second:empty;};
    double maxhp=0,top=-1,low=999,dmax=0,dmin=999;
    vector<double> ac,emb;
    bool geo=false;int similar=0;
    for(int j:ids){
        auto &a=get(j);if(&a==&empty)continue;
        int n=a.inliers();
        ac.push_back(composite(a));emb.push_back(.45*a.global+.55*a.diag);
        if(n>=20&&a.coverage>=.35&&a.diag>=.48)geo=true;
        if((!final||n>=14)&&a.valid>=.45&&a.eff()>=.78)similar++;
        if(final&&((n<10&&!(n>=6&&a.hp>=.78))||a.valid<.45))continue;
        top=max(top,a.hp);maxhp=max(maxhp,a.eff());
        if(a.hp>=.72)low=min(low,a.l1);
        dmax=max(dmax,a.direct);if(a.direct>=.8)dmin=min(dmin,a.dl1);
    }
    bool multi=similar>=2&&maxhp>=.8;
    double gate=clamp((6-low)/3,0.,1.),dg=clamp((4-dmin)/2,0.,1.);
    double am=median(ac),em=median(emb),cm=0,div=1,rm=0;
    if(final){
        cm=median(q.cal);
        vector<double> diffs,raw;
        for(size_t j=0;j<images.size();j++){diffs.push_back(abs(q.cal[j]-cm));raw.push_back(q.peak(j)[0]);}
        div=max({1e-4,1.4826*median(diffs),deviation(Mat(q.cal))});rm=median(raw);
    }
    map<int,double> scores;
    for(int j:ids){
        auto &a=get(j);bool ok=&a!=&empty;
        int n=ok?a.inliers():0;
        double score=0,aligned=0,local=0,deep=0,dense=0;
        bool bad=final&&a.diag<.26&&a.global<.34&&a.hp<.25;
        if(final){
            auto [coarse,count]=q.coarse[j];
            double z=clamp((q.cal[j]-cm)/div,-2.,6.);
            score=(1.2*q.cal[j]+.06*z+.25*clamp(q.peak(j)[0]-rm,0.,.5))*(geo?.35:1.);
            dense=log1p(pos(coarse-.45))*(geo?.25:1.);
            if(ok){
                double d=composite(a)-.10*hub[j];
                aligned=ac.size()>1?.65*(d-am)+.35*pos(d-am):.5*(d-.45);
                if(!a.dense&&a.matches>=7)local=log1p(pos(a.gauss-3));
                if(a.dense&&a.matches>=12)deep=log1p(pos(a.gauss-5.5));
                if(count>=8&&((a.matches>=7&&!a.dense&&a.gauss>=3)||(a.matches>=12&&a.dense&&a.gauss>=5.5)))score+=.30;
            }
            if(bad){local*=.35;deep*=.35;}
            if(multi){dense*=.20;local=min(3.2,local);deep=min(3.2,deep);if(aligned>0)aligned*=.35;}
            score+=.32*dense+aligned+.34*local+.28*deep;
        }
        if(ok&&!bad){
            double e=a.hp,vm=min(1.,a.valid/.55);
            if(multi&&(n>=10||(n>=6&&a.hp>=.78))&&top>=e&&top-e<=.006)e=top;
            double photo=.35*pos(e)+.20*pos(a.loc)+.15*(pos(a.ctr)+pos(a.rgb)+pos(a.lab));
            score+=1.25*photo*vm;
            if(final){
                double combined=.45*a.global+.55*a.diag;
                double gauss=log1p(pos((a.matches?a.gauss:10)-2.5));
                if(multi)gauss=min(gauss,3.4);
                score+=.48*gauss+.40*pos(1.5-a.err)*min(1.,n/20.)*(multi?.35:1.);
                if(n>=8)score+=.85*.25*log1p(n-4.);
                score+=1.35*(pos(combined-.42)+pos(.5*(combined-em)));
            }
            if(!final||(maxhp>=.78&&(n>=10||(n>=6&&a.hp>=.78)))){
                double rgb=final&&a.rgb<=.25?(a.transformed?a.hp:a.hp0):a.rgb;
                double s=.35*snr(e,.6)+.25*snr(a.loc,.5)+.15*snr(a.ctr,.55)+.15*snr(rgb,.58)+.10*snr(a.lab,.45,.99);
                if(multi){
                    s+=.32*snr(e,.72)+.20*snr(a.loc,.62)+.10*snr(a.block,.58)+.13*snr(a.ctr,.66)+
                       .12*snr(rgb,.68)+.08*snr(a.lab,.5,.99)+.05*snr(a.zn,.68);
                    score+=vm*(.85*(pos(a.diff)+.35*snr(a.diff,.68))+.45*gate*pos(log(10/(pos(a.l1)+.8))));
                    if(dmax>=max(.92,maxhp-.01)&&a.direct)
                        score+=vm*(1.60*snr(a.direct,.72,.996,4.5)+.75*snr(a.rim,.60,.994,4)+
                                   .65*dg*min(2.5,pos(log(8/(pos(a.dl1)+.5)))));
                }
                score+=2.60*s*vm;
            }
        }
        if(!std::isfinite(score))score=-INFINITY;
        scores[j]=score;
        if(ok)a.score=score;
    }
    stable_sort(ids.begin(),ids.end(),[&](int a,int b){return scores[a]>scores[b];});
    auto promote=[&](int j){auto it=find(ids.begin(),ids.end(),j);rotate(ids.begin(),it,it+1);};
    if(!final){
        int j=-1;double best=999;
        for(int k:ids){auto &a=get(k);if(isfinite(scores[k])&&a.direct>=.985&&a.rim>=.88&&a.dl1<best){j=k;best=a.dl1;}}
        if(best<=1.5)promote(j);
    }else if(ids.size()>1){
        double gap=scores[ids[0]]-scores[ids[1]];
        if(gap>=0&&gap<1.0){
            auto &a=get(ids[0]),&b=get(ids[1]);
            if(a.hp>=.75&&b.valid>=.8&&b.hp>a.hp+.03&&b.diag>a.diag+.03&&b.block>a.block&&b.l1<min(2.,a.l1))
                swap(ids[0],ids[1]);
        }
        int winner=ids[0];auto &a=get(winner);
        if(&a!=&empty)for(int k:ids){
            auto &b=get(k);
            if(abs(scores[ids[0]]-scores[k])<.001&&b.center==a.center&&b.hp==a.hp&&b.l1==a.l1)winner=min(k,winner);
        }
        // Byte-identical gallery copies can have different geometric fits. Keep gallery order.
        for(int k:ids)if(k<winner&&isfinite(scores[k])&&get(k).embedded){
            const auto &imw=images[winner],&imk=images[k];
            if(imw.file_size&&imk.file_size){
                if(imw.file_size!=imk.file_size||imw.file_hash!=imk.file_hash)continue;
            }else if(fs::file_size(imw.path)!=fs::file_size(imk.path))continue;
            ifstream x(imw.path,ios::binary),y(imk.path,ios::binary);
            using It=istreambuf_iterator<char>;
            if(x&&y&&equal(It(x),It(),It(y),It()))winner=k;
        }
        promote(winner);
    }
    int j=ids.front();auto &a=get(j);
    if(getenv("AERO_REJECTIONS")){
        for(int id:first(ids,5)){
            auto &v=get(id);
            fprintf(stderr,"rank %ld %d %d %.6f hp %.6f diag %.6f glob %.6f loc %.6f block %.6f l1 %.6f dif %.6f inl %d gauss %.6f err %.6f ctr %.5f %.5f\n",
                long(&q-qs.data()),int(final),id,scores[id],v.hp,v.diag,v.global,v.loc,v.block,v.l1,v.diff,v.matches,v.gauss,v.err,v.center.x,v.center.y);
        }
    }
    if(profile&&ids.size()>1)
        fprintf(stdout,"margin %ld %d %d %d %.12g\n",long(&q-qs.data()),int(final),j,ids[1],scores[j]-scores[ids[1]]);
    q.score=scores[j];q.center=a.center;
    if(final){
        int count=a.inliers();double cover=a.matches?a.coverage:a.valid;
        bool trusted=(count>=10&&cover>=.25&&(a.diag>=.45||a.hp>=.40||a.tight>=12))||
            (count>=4&&a.valid>=.5&&cover>=.15&&(a.diag>=.48||a.hp>=.45));
        if(&a==&empty||!(trusted||a.matches>=(a.dense?14:7)||a.diag>=.48||(q.coarse[j].second>=10&&a.diag>=.38)||(a.hp>=.45&&a.valid>=.50)))
            q.center={q.peak(j)[1],q.peak(j)[2]};
    }
}
void rank_final(const vector<int>& remaining){
    vector<double> ac,hub(images.size());
    vector<vector<double>> per(images.size());
    for(int i:remaining)for(auto& [j,v]:qs[i].hits)if(v.embedded){
        ac.push_back(composite(v));per[j].push_back(ac.back());
    }
    double med=median(ac);
    for(size_t j=0;j<per.size();j++)if(per[j].size()>=6){
        auto &x=per[j];sort(x.begin(),x.end());hub[j]=accumulate(x.begin(),x.end()-2,0.)/(x.size()-2)-med;
    }
    parallel(remaining.size(),[&](int k){rank_group(qs[remaining[k]],true,hub);},12);
}
