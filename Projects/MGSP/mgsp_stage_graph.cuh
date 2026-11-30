#ifndef MGSP_STAGE_GRAPH_CUH
#define MGSP_STAGE_GRAPH_CUH
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace mn {
inline int mgsp_env_int(const char* name,int fallback,int minimum,int maximum) {
    const char* text=std::getenv(name); if(!text)return fallback;
    char* end=nullptr; long value=std::strtol(text,&end,10);
    if(!*text || *end || value<minimum || value>maximum) {
        std::fprintf(stderr,"Invalid %s: %s\n",name,text);std::abort();
    }
    return static_cast<int>(value);
}
inline float mgsp_env_dt() {
    const char* text=std::getenv("MGSP_BENCH_DT");if(!text)return 5e-6f;
    char* end=nullptr;float value=std::strtof(text,&end);
    if(!*text || *end || !(value>0.f && value<=1e-3f)) {
        std::fprintf(stderr,"Invalid MGSP_BENCH_DT\n");std::abort();
    }
    return value;
}
// Exclusively owned by one device worker. Each buffer orientation has its own
// prelude and non-halo instance. Inter-device transfers/events remain external.
class MgspStageGraph {
    cudaGraph_t graph_=nullptr;
    cudaGraphExec_t exec_=nullptr;
    cudaGraphNode_t clear_=nullptr, reset_=nullptr, transfer_=nullptr;
    int device_=-1;
    unsigned mask_=0;
    unsigned long long builds_=0, launches_=0, updates_=0;
    double setup_ms_=0;
public:
    static void check(cudaError_t e,const char* where) {
        if(e!=cudaSuccess) {
            std::fprintf(stderr,"MGSP graph CUDA error %s: %s\n",where,cudaGetErrorString(e));std::abort();
        }
    }
    MgspStageGraph()=default;
    MgspStageGraph(const MgspStageGraph&)=delete;
    MgspStageGraph& operator=(const MgspStageGraph&)=delete;
    // Explicit cleanup occurs on the owning worker before CUDA shutdown.
    ~MgspStageGraph() { if(exec_ || graph_) reset(); }
    void reset() {
        if(!exec_ && !graph_)return;
        int old=-1;check(cudaGetDevice(&old),"get device on reset");
        if(old!=device_)check(cudaSetDevice(device_),"set device on reset");
        // Reset only at completed stage boundaries or before allocations change.
        check(cudaDeviceSynchronize(),"finish graph uses before reset");
        if(exec_)check(cudaGraphExecDestroy(exec_),"destroy graph exec");
        if(graph_)check(cudaGraphDestroy(graph_),"destroy graph");
        exec_=nullptr;graph_=nullptr;clear_=reset_=transfer_=nullptr;mask_=0;
        if(old!=device_)check(cudaSetDevice(old),"restore device");
    }
    void launch(cudaStream_t stream,const cudaKernelNodeParams* clear,
                const cudaMemsetParams* reset,const cudaKernelNodeParams* transfer) {
        const unsigned mask=(clear?1u:0u)|(reset?2u:0u)|(transfer?4u:0u);
        if(!mask) {std::fprintf(stderr,"Empty MGSP graph\n");std::abort();}
        int current=-1;check(cudaGetDevice(&current),"get launch device");
        if(exec_ && current!=device_) {std::fprintf(stderr,"MGSP graph used from wrong device\n");std::abort();}
        if(exec_ && mask!=mask_)this->reset(); // Halo count may cross zero.
        if(!exec_) {
            auto begin=std::chrono::steady_clock::now();device_=current;
            check(cudaGraphCreate(&graph_,0),"create");
            cudaGraphNode_t previous=nullptr;
            if(clear) {check(cudaGraphAddKernelNode(&clear_,graph_,nullptr,0,clear),"add clear");previous=clear_;}
            if(reset) {check(cudaGraphAddMemsetNode(&reset_,graph_,previous?&previous:nullptr,previous?1:0,reset),"add reset");previous=reset_;}
            if(transfer)check(cudaGraphAddKernelNode(&transfer_,graph_,previous?&previous:nullptr,previous?1:0,transfer),"add transfer");
            check(cudaGraphInstantiate(&exec_,graph_,nullptr,nullptr,0),"instantiate");
            mask_=mask;++builds_;
            setup_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        } else {
            // Refresh argument values including dt, pointers, structs and launch sizes.
            if(clear) {check(cudaGraphExecKernelNodeSetParams(exec_,clear_,clear),"update clear");++updates_;}
            if(reset) {check(cudaGraphExecMemsetNodeSetParams(exec_,reset_,reset),"update reset");++updates_;}
            if(transfer) {check(cudaGraphExecKernelNodeSetParams(exec_,transfer_,transfer),"update transfer");++updates_;}
        }
        check(cudaGraphLaunch(exec_,stream),"launch");++launches_;
    }
    unsigned long long launches() const{return launches_;}
    unsigned long long builds() const{return builds_;}
    unsigned long long updates() const{return updates_;}
    double setup_ms() const{return setup_ms_;}
};
} // namespace mn
#endif
