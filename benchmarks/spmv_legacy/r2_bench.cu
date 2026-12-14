// r2_bench.cu — standalone SpMV evaluation driver.
//
// One process: one matrix, an ordered list of variants. Every variant gets
// a numerical check before timing (criterion: long-double CPU
// reference, original row order, signed vector, |y-y_ref| <= 1e-12*s_row +
// 1e-14*s_max). Timing: 50 warm-up calls,
// then 11 CUDA-event-bracketed batches of 1000 calls (200 calls when one
// estimated call exceeds 0.5 ms); the variant value per process is the
// median of the 11 batch values. Setup/preprocess/upload costs are timed
// separately, never inside event windows. The L2 persistence window is set
// before warm-up for the window variants and cleared after every variant.
// Profile mode: warm-up then 3 calls bracketed by cudaProfilerStart/Stop
// (NVTX headers are absent in this CUDA install; ncu runs with
// --profile-from-start off instead).

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cusparse.h>

#include "mmio.h"
#include "spmv.h"
#include "reordering.h"
#include "convert.h"
#include "kernel.h"
#include "gpu_detect.h"
#include "r2_gx.h"

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static FILE* J = NULL;
static void jfail(const std::string& what, int code)
{
    fprintf(stderr, "R2_BENCH FAILURE: %s\n", what.c_str());
    if (J) {
        std::string esc;
        for (char c : what) { if (c=='"'||c=='\\') esc += '\\'; esc += c; }
        fprintf(J, "  \"ok\": false,\n  \"failure\": \"%s\"\n}\n", esc.c_str());
        fflush(J); fclose(J); J=NULL;
    }
    exit(code);
}
#define CUDA_OK(call) do { cudaError_t e_=(call); if(e_!=cudaSuccess) \
    jfail(std::string(#call)+": cuda: "+cudaGetErrorString(e_),2);} while(0)

static std::string cs_name(cusparseStatus_t s)
{ const char* n=cusparseGetErrorName(s); return n?n:"UNKNOWN"; }
static std::string cs_str(cusparseStatus_t s)
{ const char* n=cusparseGetErrorString(s); return n?n:"unknown"; }
static void cs_ok(cusparseStatus_t s, const char* who)
{
    if (s!=CUSPARSE_STATUS_SUCCESS)
        jfail(std::string(who)+": cusparse "+cs_name(s)+" ("+cs_str(s)+")",2);
}

static std::string uuid_string(int dev)
{
    CUuuid u;
    CUdevice cudev;
    if (cuDeviceGet(&cudev,dev)!=CUDA_SUCCESS) return "unknown";
    if (cuDeviceGetUuid(&u,cudev)!=CUDA_SUCCESS) return "unknown";
    const unsigned char* b=(const unsigned char*)u.bytes;
    char buf[64];
    snprintf(buf,sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7],
        b[8],b[9],b[10],b[11],b[12],b[13],b[14],b[15]);
    return buf;
}

// ---------------------------------------------------------------- verify
struct VerifyStat {
    bool passed=false, finite_ok=true;
    double max_abs=0, norm_l2=0, max_frac=0;
    long long fail_row=-1;
};
static void cpu_reference(const std::vector<int>& rp, const std::vector<int>& ci,
                          const std::vector<double>& v, const double* x,
                          std::vector<long double>& y_ref,
                          std::vector<long double>& s_row)
{
    int n=(int)rp.size()-1;
    y_ref.resize(n); s_row.resize(n);
    for (int r=0;r<n;r++) {
        long double acc=0,sab=0;
        for (int k=rp[r];k<rp[r+1];k++) {
            long double p=(long double)v[k]*(long double)x[ci[k]];
            acc+=p; sab+=fabsl(p);
        }
        y_ref[r]=acc; s_row[r]=sab;
    }
}
static VerifyStat verify_rows(int n, const double* y,
                              const std::vector<long double>& y_ref,
                              const std::vector<long double>& s_row)
{
    VerifyStat st;
    st.passed=true;
    long double s_max=0,sr=0,sd=0;
    for (int r=0;r<n;r++) if (s_row[r]>s_max) s_max=s_row[r];
    for (int r=0;r<n;r++) {
        if (!std::isfinite(y[r])) { st.finite_ok=false; st.passed=false;
            if (st.fail_row<0) st.fail_row=r; continue; }
        long double err=fabsl((long double)y[r]-y_ref[r]);
        double e=(double)err;
        if (e>st.max_abs) st.max_abs=e;
        sr+=y_ref[r]*y_ref[r]; sd+=err*err;
        if (s_max==0.0L) { if (err!=0.0L){st.passed=false; if(st.fail_row<0)st.fail_row=r;} }
        else {
            double allow=(double)(1e-12L*s_row[r]+1e-14L*s_max);
            double frac=err>0?e/allow:0.0;
            if (frac>st.max_frac) st.max_frac=frac;
            if (err>(long double)allow){st.passed=false; if(st.fail_row<0)st.fail_row=r;}
        }
    }
    st.norm_l2=(sr>0)?(double)sqrtl(sd/sr):st.max_abs;
    return st;
}
static void fill_signed(int n, double* x)
{
    for (int j=0;j<n;j++)
        x[j]=(double)((int64_t)(((uint64_t)j*17u+3u)%257u)-128)/128.0;
}

// -------------------------------------------------------------- matrix IO
struct Mat {
    int n=0;
    long long stored=0, nnz=0;
    std::vector<int> rp, ci;
    std::vector<double> v;
    bool pattern_symmetric=false, values_symmetric=false, symmetric_file=false;
};

static void read_matrix(const char* path, matrixCOO* mat, Mat* M)
{
    FILE* f=fopen(path,"r");
    if(!f) jfail(std::string("cannot open ")+path,2);
    MM_typecode code;
    if (mm_read_banner(f,&code)!=0) jfail("bad Matrix Market banner",2);
    M->symmetric_file = mm_is_symmetric(code)!=0;
    if (!mm_is_coordinate(code)||!(mm_is_real(code)||mm_is_integer(code))||mm_is_skew(code))
        jfail("unsupported Matrix Market type",2);
    int rows,cols,nnzf;
    if (mm_read_mtx_crd_size(f,&rows,&cols,&nnzf)!=0) jfail("mm_read_mtx_crd_size",2);
    if (rows!=cols) jfail("non-square matrix",2);
    M->n=rows; M->stored=nnzf;

    std::vector<int> fi(nnzf),fj(nnzf);
    std::vector<double> fv(nnzf);
    long long off=0;
    for (int i=0;i<nnzf;i++) {
        int ti,tj; double tv;
        if (fscanf(f,"%d %d %lg",&ti,&tj,&tv)!=3)
            jfail("entry parse error at "+std::to_string(i),2);
        if (ti<1||ti>rows||tj<1||tj>cols)
            jfail("index out of range at "+std::to_string(i),2);
        fi[i]=ti-1; fj[i]=tj-1; fv[i]=tv;
        if (fi[i]!=fj[i]) off++;
    }
    fclose(f);
    long long total=nnzf+(M->symmetric_file?off:0);
    M->nnz=total;

    std::vector<int> cnt(rows,0);
    for (int i=0;i<nnzf;i++) {
        cnt[fi[i]]++;
        if (M->symmetric_file&&fi[i]!=fj[i]) cnt[fj[i]]++;
    }
    M->rp.assign(rows+1,0);
    for (int i=1;i<=rows;i++) M->rp[i]=M->rp[i-1]+cnt[i-1];
    M->ci.assign(total,0); M->v.assign(total,0.0);
    std::vector<int> fl(rows,0);
    for (int i=0;i<nnzf;i++) {
        int r=fi[i],c=fj[i]; double v=fv[i];
        int p=M->rp[r]+fl[r]++; M->ci[p]=c; M->v[p]=v;
        if (M->symmetric_file&&r!=c){ p=M->rp[c]+fl[c]++; M->ci[p]=r; M->v[p]=v; }
    }
    fi.clear(); fi.shrink_to_fit(); fj.clear(); fj.shrink_to_fit();
    fv.clear(); fv.shrink_to_fit();

    std::vector<std::pair<int,double> > tmp;
    for (int r=0;r<rows;r++) {
        int b=M->rp[r],e=M->rp[r+1];
        tmp.clear();
        for (int k=b;k<e;k++) tmp.push_back(std::make_pair(M->ci[k],M->v[k]));
        std::sort(tmp.begin(),tmp.end());
        for (int k=b;k<e;k++){ M->ci[k]=tmp[k-b].first; M->v[k]=tmp[k-b].second; }
        for (int k=b+1;k<e;k++)
            if (M->ci[k]==M->ci[k-1]) jfail("duplicate entry in row "+std::to_string(r),2);
    }

    { // structural pattern symmetry + exact value symmetry
        bool ps=true, vs=true; long long bad=0;
        for (int r=0;r<rows&&(ps||vs);r++) {
            for (int k=M->rp[r];k<M->rp[r+1];k++) {
                int c=M->ci[k];
                if (c==r) continue;
                int lo=M->rp[c],hi=M->rp[c+1];
                int pos=(int)(std::lower_bound(M->ci.begin()+lo,M->ci.begin()+hi,r)-M->ci.begin());
                if (pos>=M->rp[c+1]||M->ci[pos]!=r){ ps=false; vs=false; bad++; }
                else if (M->v[pos]!=M->v[k]){ vs=false; bad++; }
                if (bad>200000) break;
            }
        }
        M->pattern_symmetric=ps; M->values_symmetric=vs;
    }

    memset(mat,0,sizeof(*mat));
    mat->dimension=rows; mat->totalNum=(int)total;
    mat->I=(int*)malloc(total*sizeof(int));
    mat->J=(int*)malloc(total*sizeof(int));
    mat->V=(double*)malloc(total*sizeof(double));
    mat->rowIdx=(int*)malloc((rows+1)*sizeof(int));
    mat->numInRow=(int*)calloc(rows,sizeof(int));
    mat->numInRow2=(int*)calloc(rows,sizeof(int));
    mat->partBoundary=(int*)calloc(rows,sizeof(int));
    mat->reorderList=(int*)calloc(rows,sizeof(int));
    mat->diag=(double*)malloc(rows*sizeof(double));
    memcpy(mat->rowIdx,M->rp.data(),(rows+1)*sizeof(int));
    int maxc=0;
    for (int r=0;r<rows;r++) {
        for (int k=M->rp[r];k<M->rp[r+1];k++) {
            mat->I[k]=r; mat->J[k]=M->ci[k]; mat->V[k]=M->v[k];
            if (M->ci[k]==r) mat->diag[r]=M->v[k];
        }
        maxc=std::max(maxc,M->rp[r+1]-M->rp[r]);
    }
    mat->maxCol=maxc;
}

// sort CSR-placed arrays into per-row column order
static void sort_csr(int n, const int* rp, const int* ci, const double* v,
                     std::vector<int>& os, std::vector<double>& ov)
{
    long long nnz=rp[n];
    os.assign(nnz,0); ov.assign(nnz,0.0);
    std::vector<std::pair<int,double> > tmp;
    for (int r=0;r<n;r++) {
        int b=rp[r],e=rp[r+1];
        tmp.clear();
        for (int k=b;k<e;k++) tmp.push_back(std::make_pair(ci[k],v[k]));
        std::sort(tmp.begin(),tmp.end());
        for (int k=b;k<e;k++){ os[k]=tmp[k-b].first; ov[k]=tmp[k-b].second; }
        for (int k=b+1;k<e;k++)
            if (os[k]==os[k-1]) jfail("duplicate in permuted row "+std::to_string(r),2);
    }
}

// ------------------------------------------------------------ SELL builder
struct Sell { int numSlices, sliceSize; std::vector<int> sp, ci;
              std::vector<double> v; long long padded; };
static Sell build_sell(int n, const int* rp, const int* ci, const double* v, int ss)
{
    Sell s; s.sliceSize=ss;
    int ns=(n+ss-1)/ss; s.numSlices=ns;
    std::vector<int> maxnnz(ns,0);
    for (int q=0;q<ns;q++) {
        int b=q*ss,e=std::min(b+ss,n),mx=0;
        for (int r=b;r<e;r++) mx=std::max(mx,rp[r+1]-rp[r]);
        maxnnz[q]=mx;
    }
    long long tot=0;
    for (int q=0;q<ns;q++) tot+=(long long)maxnnz[q]*ss;
    if (tot>2147483000LL) { s.padded=-1; s.sp.assign(2,0); return s; }
    s.sp.assign(ns+1,0);
    for (int q=0;q<ns;q++) s.sp[q+1]=s.sp[q]+(int)((long long)maxnnz[q]*ss);
    s.padded=tot;
    s.ci.assign(tot,-1); s.v.assign(tot,0.0);
    #pragma omp parallel for schedule(dynamic)
    for (int q=0;q<ns;q++) {
        int b=q*ss; long long off=s.sp[q];
        for (int r=0;r<ss;r++) {
            int g=b+r; if (g>=n) continue;
            for (int k=rp[g];k<rp[g+1];k++) {
                int j=k-rp[g];
                s.ci[off+(long long)j*ss+r]=ci[k]; s.v[off+(long long)j*ss+r]=v[k];
            }
        }
    }
    return s;
}
// ---------------------------------------------------------------- main
struct Args {
    std::string matrix, name="?", output, mode="measure", expect_uuid, perm_out;
    std::string expected_reorder="?";
    std::vector<std::string> variants;
    int warmup=50, batches=11, calls=1000, calls_large=200;
    double large_ms=0.5;
};

struct VariantResult {
    std::string name;
    bool ran=false, supported=true, passed=false, timed=false;
    std::string status, pre_status="not_called", pre_str="-", depends_on;
    double pre_ms=-1, setup_ms=0, upload_ms=0;
    long long buffer_bytes=0, padded=0;
    int calls_per_batch=1000;
    std::vector<double> batch_ms;
    double median_ms=-1, max_abs=-1, max_frac=-1, norm_l2=-1;
    long long fail_row=-1;
};

static double median_of(std::vector<double> x)
{
    if (x.empty()) return -1;
    std::sort(x.begin(),x.end());
    size_t m=x.size()/2;
    return x.size()%2 ? x[m] : 0.5*(x[m-1]+x[m]);
}

static bool is_ehyb_name(const std::string& v)
{
    return v=="EHYB"||v=="EHYB_noL2"||v=="EHYB_v2"||v=="EHYB_v2_noL2"
        || v.rfind("GX_",0)==0;
}
static bool is_perm_name(const std::string& v){ return v.rfind("R_",0)==0; }

int main(int argc, char** argv)
{
    Args a;
    for (int i=1;i<argc;i++) {
        std::string s=argv[i];
        std::string nxt_v;
        bool has=false;
        auto nxt=[&]()->std::string{
            if (++i>=argc) jfail("missing value "+s,1);
            nxt_v=argv[i]; has=true; return nxt_v;
        };
        if(s=="--matrix") a.matrix=nxt();
        else if(s=="--name") a.name=nxt();
        else if(s=="--output") a.output=nxt();
        else if(s=="--mode") a.mode=nxt();
        else if(s=="--variants"){ std::string v=nxt(); size_t p=0;
            while((p=v.find(','))!=std::string::npos){
                if(p) a.variants.push_back(v.substr(0,p)); v=v.substr(p+1); }
            if(!v.empty()) a.variants.push_back(v); }
        else if(s=="--expect-uuid") a.expect_uuid=nxt();
        else if(s=="--expected-reorder") a.expected_reorder=nxt();
        else if(s=="--perm-out") a.perm_out=nxt();
        else if(s=="--warmup") a.warmup=atoi(nxt().c_str());
        else if(s=="--batches") a.batches=atoi(nxt().c_str());
        else if(s=="--calls") a.calls=atoi(nxt().c_str());
        else if(s=="--calls-large") a.calls_large=atoi(nxt().c_str());
        else if(s=="--large-ms") a.large_ms=atof(nxt().c_str());
        else jfail("unknown argument "+s,1);
    }
    if (a.matrix.empty()||a.output.empty()||a.variants.empty())
        jfail("--matrix/--output/--variants required",1);
    if (a.mode!="measure"&&a.mode!="profile"&&a.mode!="check")
        jfail("--mode must be measure|profile|check",1);

    bool any_natural=false, any_perm=false, any_ehyb=false;
    for (size_t i=0;i<a.variants.size();i++) {
        if (is_perm_name(a.variants[i])) any_perm=true;
        else if (is_ehyb_name(a.variants[i])) any_ehyb=true;
        else any_natural=true;
    }

    J=fopen(a.output.c_str(),"w");
    if(!J) jfail("cannot write output",1);
    fprintf(J,"{\n  \"round\": 2,\n  \"mode\": \"%s\",\n  \"matrix\": \"%s\",\n  \"name\": \"%s\",\n",
            a.mode.c_str(),a.matrix.c_str(),a.name.c_str());

    // ---- GPU binding (hard rule) ----------------------------------------
    int ndev=0;
    CUDA_OK(cudaGetDeviceCount(&ndev));
    if (ndev!=1) jfail("expected exactly one visible CUDA device, got "+std::to_string(ndev),6);
    std::string got_uuid=uuid_string(0);
    if (!a.expect_uuid.empty()&&got_uuid!=a.expect_uuid)
        jfail("visible GPU UUID "+got_uuid+" != required "+a.expect_uuid,6);
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop,0));

    int cver=0, driver_ver=0;
    cudaRuntimeGetVersion(&cver); cudaDriverGetVersion(&driver_ver);
    cusparseHandle_t h0; cusparseCreate(&h0);
    int cusparse_ver=0;
    { // cusparseGetVersion exists in this 12.5 header; ignore deprecation
        #pragma GCC diagnostic push
        #pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        cusparseGetVersion(h0,&cusparse_ver);
        #pragma GCC diagnostic pop
    }
    cusparseDestroy(h0);

    fprintf(J,"  \"device\": {\"name\":\"%s\",\"uuid\":\"%s\",\"cc\":\"%d.%d\",\"sm_count\":%d,"
              "\"shared_mem_per_sm\":%llu,\"shared_mem_per_block_optin\":%llu,\"l2_bytes\":%llu,"
              "\"global_mem_bytes\":%llu},\n",
            prop.name,got_uuid.c_str(),prop.major,prop.minor,prop.multiProcessorCount,
            (unsigned long long)prop.sharedMemPerMultiprocessor,
            (unsigned long long)prop.sharedMemPerBlockOptin,
            (unsigned long long)prop.l2CacheSize,
            (unsigned long long)prop.totalGlobalMem);
    fprintf(J,"  \"versions\": {\"cuda_runtime\":%d,\"cuda_driver\":%d,"
              "\"cusparse_runtime_call\":%d,\"cusparse_header_macro\":%d,"
              "\"cusparse_so\":\"libcusparse.so.12 (conda env cuda, sha256 1e191add...54723)\"},\n",
            cver,driver_ver,cusparse_ver,CUSPARSE_VERSION);
    fprintf(J,"  \"env\": {\"OMP_NUM_THREADS\":\"%s\"},\n",
            getenv("OMP_NUM_THREADS")?getenv("OMP_NUM_THREADS"):"unset");
    fprintf(J,"  \"mtmetis\": {\"nthreads\": 16, \"seed\": \"library default (not set)\"},\n");
    fflush(J);

    GPUConfig cfg_gpu=detectGPU(0);

    // ---- read matrix ------------------------------------------------------
    double t0=now_ms();
    matrixCOO mat; Mat M;
    read_matrix(a.matrix.c_str(),&mat,&M);
    double t_read=now_ms()-t0;
    int n=M.n; long long nnz=M.nnz;
    fprintf(J,"  \"matrix_info\": {\"n\": %d, \"stored_entries\": %lld, \"expanded_nnz\": %lld,"
              " \"pattern_symmetric\": %s, \"values_symmetric\": %s, \"symmetric_file_banner\": %s,"
              " \"read_ms\": %.1f},\n",
            n,M.stored,nnz,M.pattern_symmetric?"true":"false",
            M.values_symmetric?"true":"false",M.symmetric_file?"true":"false",t_read);
    fflush(J);

    { // row stats
        long long mn=LLONG_MAX,mx=0,sum=0;
        for (int r=0;r<n;r++){ long long c=M.rp[r+1]-M.rp[r];
            mn=std::min(mn,c); mx=std::max(mx,c); sum+=c; }
        double mean=(double)sum/n, var=0;
        for (int r=0;r<n;r++){ double d=(M.rp[r+1]-M.rp[r])-mean; var+=d*d; }
        var/=n;
        fprintf(J,"  \"row_stats\": {\"min\":%lld,\"mean\":%.3f,\"max\":%lld,\"cv\":%.3f},\n",
                mn,mean,mx,mean>0?sqrt(var)/mean:0.0);
    }

    EHYBParams ep=calculateEHYBParams(&cfg_gpu,n);
    mat.nParts=ep.nParts;
    mat.vectorCacheSize=(uint16_t)ep.vectorCacheSize;
    mat.kernelPerPart=ep.kernelPerPart;
    if ((int)mat.vectorCacheSize!=ep.vectorCacheSize) jfail("vectorCacheSize overflow",2);
    fprintf(J,"  \"ehyb_params\": {\"sm_count\":%d,\"nParts\":%d,\"multiplier\":%.3f,"
              "\"vector_cache_size\":%d,\"kernelPerPart\":%d},\n",
            cfg_gpu.smCount,ep.nParts,(double)ep.nParts/cfg_gpu.smCount,
            ep.vectorCacheSize,ep.kernelPerPart);
    std::string chosen_reorder=M.pattern_symmetric?"sym":"unsym";
    fprintf(J,"  \"reorder\": {\"chosen\": \"%s\", \"expected\": \"%s\", \"mismatch\": %s},\n",
            chosen_reorder.c_str(),a.expected_reorder.c_str(),
            (a.expected_reorder!="?"&&a.expected_reorder!=chosen_reorder)?"true":"false");
    fflush(J);

    // ---- reference --------------------------------------------------------
    std::vector<double> x_nat(n), x_perm(n);
    fill_signed(n,x_nat.data());
    t0=now_ms();
    std::vector<long double> y_ref,s_row;
    cpu_reference(M.rp,M.ci,M.v,x_nat.data(),y_ref,s_row);
    fprintf(J,"  \"reference_ms\": %.1f,\n",now_ms()-t0);
    fflush(J);

    // ---- reorder (always: permutation artifact) ---------------------------
    t0=now_ms();
    if (chosen_reorder=="unsym") matrixReorder_unsym(&mat);
    else matrixReorder(&mat);
    double t_reorder=now_ms()-t0;
    std::vector<int> reorderList(mat.reorderList,mat.reorderList+n);
    std::vector<int> partBoundary(mat.partBoundary,mat.partBoundary+ep.nParts+1);
    if (!a.perm_out.empty()) {
        FILE* pf=fopen(a.perm_out.c_str(),"wb");
        if(!pf) jfail("cannot write perm artifact",2);
        fwrite(reorderList.data(),sizeof(int),n,pf);
        fwrite(partBoundary.data(),sizeof(int),ep.nParts+1,pf);
        fclose(pf);
    }
    for (int j=0;j<n;j++) x_perm[reorderList[j]]=x_nat[j];

    // partition stats (from reordered CSR placement, before host frees)
    {
        long long rmin=LLONG_MAX,rmax=0,pmin=LLONG_MAX,pmax=0,psum=0;
        for (int p=0;p<ep.nParts;p++) {
            long long rows=partBoundary[p+1]-partBoundary[p];
            rmin=std::min(rmin,rows); rmax=std::max(rmax,rows);
            long long pz=0;
            for (int r=partBoundary[p];r<partBoundary[p+1];r++)
                pz+=mat.rowIdx[r+1]-mat.rowIdx[r];
            pmin=std::min(pmin,pz); pmax=std::max(pmax,pz); psum+=pz;
        }
        fprintf(J,"  \"partition_stats\": {\"rows_min\":%lld,\"rows_max\":%lld,"
                  "\"nnz_min\":%lld,\"nnz_max\":%lld,\"nnz_mean\":%.1f},\n",
                rmin,rmax,pmin,pmax,(double)psum/ep.nParts);
        fflush(J);
    }

    // host CSR of B (only when R_* variants are requested)
    std::vector<int> rpB,ciB; std::vector<double> vB;
    if (any_perm) {
        rpB.assign(mat.rowIdx,mat.rowIdx+n+1);
        sort_csr(n,mat.rowIdx,mat.J,mat.V,ciB,vB);
    }

    // EHYB device structures (only when EHYB/GX/v2 requested)
    matrixEHYB ehyb_d; int* biasIdxBlock_d=NULL;
    int sizeBlockELL=0,sizeER=0,numOfRowER=0;
    double t_ehybsetup=0;
    if (any_ehyb) {
        t0=now_ms();
        ehybSetupDevice(&mat,&ehyb_d,&biasIdxBlock_d,&sizeBlockELL,&sizeER);
        CUDA_OK(cudaDeviceSynchronize());
        t_ehybsetup=now_ms()-t0;
        numOfRowER=ehyb_d.numOfRowER;
        long long ellNnz=nnz-sizeER;
        double ell_pad=sizeBlockELL>0?100.0*(sizeBlockELL-ellNnz)/(double)sizeBlockELL:0.0;
        long long ehyb_bytes=
            (long long)sizeBlockELL*(sizeof(double)+sizeof(int16_t))+
            (long long)ep.nParts*(ep.vectorCacheSize/32)*(sizeof(int16_t)+sizeof(int))+
            (long long)(ep.nParts+1)*sizeof(int)+
            (long long)numOfRowER*(sizeof(int)+sizeof(double))+
            (long long)((numOfRowER+31)/32)*(sizeof(int)+sizeof(int16_t))+
            (long long)sizeER*(sizeof(int)+sizeof(double))+sizeof(int);
        fprintf(J,"  \"ehyb_stats\": {\"er_nnz\":%lld,\"er_pct\":%.3f,\"er_rows\":%d,"
                  "\"er_rows_pct\":%.3f,\"ell_stored\":%lld,\"ell_padding_pct\":%.3f,"
                  "\"device_bytes_approx\":%lld,\"reorder_ms\":%.1f,\"ehyb_setup_ms\":%.1f},\n",
                (long long)sizeER,100.0*sizeER/(double)nnz,numOfRowER,100.0*numOfRowER/(double)n,
                (long long)sizeBlockELL,ell_pad,ehyb_bytes,t_reorder,t_ehybsetup);
        fflush(J);
    } else {
        fprintf(J,"  \"ehyb_stats\": {\"reorder_ms\": %.1f, \"note\": \"ehyb setup skipped\"},\n",
                t_reorder);
        fflush(J);
    }

    free(mat.I); free(mat.J); free(mat.V); free(mat.rowIdx);
    free(mat.numInRow); free(mat.numInRow2); free(mat.diag);
    mat.I=NULL;
    if (!any_natural&&!any_perm){
        M.ci.clear(); M.ci.shrink_to_fit();
        M.v.clear(); M.v.shrink_to_fit();
    }

    // ---- device buffers ----------------------------------------------------
    double *d_x=NULL,*d_xp=NULL,*d_y=NULL;
    if (any_natural) { CUDA_OK(cudaMalloc(&d_x,(size_t)n*sizeof(double)));
        CUDA_OK(cudaMemcpy(d_x,x_nat.data(),(size_t)n*sizeof(double),cudaMemcpyHostToDevice)); }
    if (any_perm||any_ehyb) { CUDA_OK(cudaMalloc(&d_xp,(size_t)n*sizeof(double)));
        CUDA_OK(cudaMemcpy(d_xp,x_perm.data(),(size_t)n*sizeof(double),cudaMemcpyHostToDevice)); }
    CUDA_OK(cudaMalloc(&d_y,(size_t)n*sizeof(double)));

    int* d_rp=NULL; int* d_ci=NULL; double* d_v=NULL; int* d_rows=NULL;
    int* d_rpB=NULL; int* d_ciB=NULL; double* d_vB=NULL; int* d_rowsB=NULL;
    std::vector<int> rows_nat;
    double upload_nat_ms=0, upload_perm_ms=0;
    auto need_natural=[&]()->double{
        if (!d_rp) {
            double u0=now_ms();
            CUDA_OK(cudaMalloc(&d_rp,(size_t)(n+1)*sizeof(int)));
            CUDA_OK(cudaMalloc(&d_ci,(size_t)nnz*sizeof(int)));
            CUDA_OK(cudaMalloc(&d_v,(size_t)nnz*sizeof(double)));
            CUDA_OK(cudaMemcpy(d_rp,M.rp.data(),(size_t)(n+1)*sizeof(int),cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ci,M.ci.data(),(size_t)nnz*sizeof(int),cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_v,M.v.data(),(size_t)nnz*sizeof(double),cudaMemcpyHostToDevice));
            CUDA_OK(cudaDeviceSynchronize());
            upload_nat_ms=now_ms()-u0;
        }
        return upload_nat_ms;
    };
    auto need_perm=[&]()->double{
        if (!d_rpB) {
            double u0=now_ms();
            CUDA_OK(cudaMalloc(&d_rpB,(size_t)(n+1)*sizeof(int)));
            CUDA_OK(cudaMalloc(&d_ciB,(size_t)nnz*sizeof(int)));
            CUDA_OK(cudaMalloc(&d_vB,(size_t)nnz*sizeof(double)));
            CUDA_OK(cudaMemcpy(d_rpB,rpB.data(),(size_t)(n+1)*sizeof(int),cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ciB,ciB.data(),(size_t)nnz*sizeof(int),cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_vB,vB.data(),(size_t)nnz*sizeof(double),cudaMemcpyHostToDevice));
            CUDA_OK(cudaDeviceSynchronize());
            upload_perm_ms=now_ms()-u0;
        }
        return upload_perm_ms;
    };
    auto free_natural=[&](){ cudaFree(d_rp);cudaFree(d_ci);cudaFree(d_v);cudaFree(d_rows);
        d_rp=NULL;d_ci=NULL;d_v=NULL;d_rows=NULL; };
    auto free_perm=[&](){ cudaFree(d_rpB);cudaFree(d_ciB);cudaFree(d_vB);cudaFree(d_rowsB);
        d_rpB=NULL;d_ciB=NULL;d_vB=NULL;d_rowsB=NULL; };

    // ---- L2 persistence window ---------------------------------------------
    bool window_active=false;
    auto clear_window=[&](){
        cudaStreamAttrValue attr; memset(&attr,0,sizeof(attr));
        attr.accessPolicyWindow.num_bytes=0;
        if (cudaStreamSetAttribute(0,cudaStreamAttributeAccessPolicyWindow,&attr)!=cudaSuccess)
            cudaGetLastError();
        if (cudaCtxResetPersistingL2Cache()!=cudaSuccess) cudaGetLastError();
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,0)!=cudaSuccess) cudaGetLastError();
        window_active=false;
    };
    auto set_window=[&](double* x_d){
        size_t vectorBytes=(size_t)n*sizeof(double);
        size_t reserve=(size_t)(prop.l2CacheSize*0.75);
        if (reserve>vectorBytes) reserve=vectorBytes;
        CUDA_OK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,reserve));
        cudaStreamAttrValue attr; memset(&attr,0,sizeof(attr));
        attr.accessPolicyWindow.base_ptr=(void*)x_d;
        attr.accessPolicyWindow.num_bytes=vectorBytes>prop.accessPolicyMaxWindowSize
            ?prop.accessPolicyMaxWindowSize:vectorBytes;
        attr.accessPolicyWindow.hitRatio=1.0f;
        attr.accessPolicyWindow.hitProp=cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp=cudaAccessPropertyStreaming;
        CUDA_OK(cudaStreamSetAttribute(0,cudaStreamAttributeAccessPolicyWindow,&attr));
        window_active=true;
    };
    // ---- variant ordering ---------------------------------------------------
    std::vector<std::string> order=a.variants;
    for (size_t i=0;i<order.size();i++)
        if (order[i]=="CSR_L2x")
            for (int k=0;k<4;k++) {
                static const char* dep[4]={"CSR_ALG1","CSR_ALG2","CSR_ALG1_pre","CSR_ALG2_pre"};
                std::string d=dep[k];
                bool before=false;
                size_t later=order.size();
                for (size_t j=0;j<order.size();j++) {
                    if (order[j]!=d) continue;
                    if (j<i) before=true; else later=j;
                }
                if (before) continue;
                if (later<order.size()) order.erase(order.begin()+later);
                order.insert(order.begin()+i,d);
                i++;
            }
    std::vector<VariantResult> results;
    results.reserve(order.size()+4);
    int processed=0;
    auto remaining=[&](int grp)->bool{ // 0 nat, 1 perm, 2 ehyb
        for (size_t i=processed;i<order.size();i++) {
            bool perm=is_perm_name(order[i]);
            bool ehyb=is_ehyb_name(order[i]);
            if (grp==0&&!perm&&!ehyb) return true;
            if (grp==1&&perm) return true;
            if (grp==2&&ehyb) return true;
        }
        return false;
    };

    std::vector<double> y_host(n),y_ro(n);

    auto run_batched=[&](VariantResult& vr, const std::function<void()>& one){
        if (a.mode=="check") { vr.status="CHECKED_ONLY"; return; }
        for (int i=0;i<a.warmup;i++) one();
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaGetLastError());
        cudaEvent_t e0,e1; CUDA_OK(cudaEventCreate(&e0)); CUDA_OK(cudaEventCreate(&e1));
        float est=0;
        CUDA_OK(cudaEventRecord(e0)); one(); CUDA_OK(cudaEventRecord(e1));
        CUDA_OK(cudaEventSynchronize(e1)); CUDA_OK(cudaEventElapsedTime(&est,e0,e1));
        vr.calls_per_batch=(est>(float)a.large_ms)?a.calls_large:a.calls;
        if (a.mode=="profile") {
            CUDA_OK(cudaProfilerStart());
            one(); one(); one();
            CUDA_OK(cudaProfilerStop());
            CUDA_OK(cudaDeviceSynchronize());
            vr.timed=false;
        } else {
            for (int b=0;b<a.batches;b++) {
                cudaEvent_t s,t;
                CUDA_OK(cudaEventCreate(&s)); CUDA_OK(cudaEventCreate(&t));
                CUDA_OK(cudaEventRecord(s));
                for (int c=0;c<vr.calls_per_batch;c++) one();
                CUDA_OK(cudaEventRecord(t)); CUDA_OK(cudaEventSynchronize(t));
                float ms; CUDA_OK(cudaEventElapsedTime(&ms,s,t));
                vr.batch_ms.push_back((double)ms/vr.calls_per_batch);
                cudaEventDestroy(s); cudaEventDestroy(t);
            }
            CUDA_OK(cudaGetLastError());
            vr.median_ms=median_of(vr.batch_ms);
            vr.timed=true;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    };

    auto find_result=[&](const std::string& nm)->VariantResult*{
        for (size_t i=0;i<results.size();i++)
            if (results[i].name==nm) return &results[i];
        return NULL;
    };

    // generic cuSPARSE variant: fmt 0=CSR 1=COO 2=SELL
    auto run_cusparse=[&](VariantResult& vr, int fmt, int slice, bool permuted, bool pre){
        vr.upload_ms = permuted? need_perm() : need_natural();
        cusparseHandle_t h; cs_ok(cusparseCreate(&h),"create");
        cs_ok(cusparseSetStream(h,0),"setStream");
        double* d_xv=permuted?d_xp:d_x;
        int* rp_d=permuted?d_rpB:d_rp;
        int* ci_d=permuted?d_ciB:d_ci;
        double* v_d=permuted?d_vB:d_v;
        const std::vector<int>* rp_h=permuted?&rpB:&M.rp;
        const int* ci_h=permuted?ciB.data():M.ci.data();
        const double* v_h=permuted?vB.data():M.v.data();
        cusparseSpMatDescr_t matD=NULL;
        int* d_sp=NULL; int* d_sc=NULL; double* d_sv=NULL;
        double t_setup0=now_ms();
        bool abort_variant=false;
        if (fmt==0) {
            cs_ok(cusparseCreateCsr(&matD,n,n,nnz,rp_d,ci_d,v_d,CUSPARSE_INDEX_32I,
                CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F),"CreateCsr");
        } else if (fmt==1) {
            int** slot=permuted?&d_rowsB:&d_rows;
            if (*slot==NULL) {
                std::vector<int> rr((size_t)nnz);
                for (int q=0;q<n;q++)
                    for (int k=(*rp_h)[q];k<(*rp_h)[q+1];k++) rr[k]=q;
                CUDA_OK(cudaMalloc(slot,(size_t)nnz*sizeof(int)));
                CUDA_OK(cudaMemcpy(*slot,rr.data(),(size_t)nnz*sizeof(int),cudaMemcpyHostToDevice));
            }
            cs_ok(cusparseCreateCoo(&matD,n,n,nnz,*slot,ci_d,v_d,CUSPARSE_INDEX_32I,
                CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F),"CreateCoo");
        } else {
            Sell s=build_sell(n,rp_h->data(),ci_h,v_h,slice);
            if (s.padded<0) {
                vr.supported=false; vr.status="PADDED_ENTRIES_EXCEED_INT32";
                abort_variant=true;
            } else {
                vr.padded=s.padded;
                CUDA_OK(cudaMalloc(&d_sp,(size_t)(s.numSlices+1)*sizeof(int)));
                CUDA_OK(cudaMalloc(&d_sc,(size_t)s.ci.size()*sizeof(int)));
                CUDA_OK(cudaMalloc(&d_sv,(size_t)s.v.size()*sizeof(double)));
                CUDA_OK(cudaMemcpy(d_sp,s.sp.data(),(size_t)(s.numSlices+1)*sizeof(int),cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_sc,s.ci.data(),s.ci.size()*sizeof(int),cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_sv,s.v.data(),s.v.size()*sizeof(double),cudaMemcpyHostToDevice));
                s.ci.clear(); s.ci.shrink_to_fit();
                s.v.clear(); s.v.shrink_to_fit();
                s.sp.clear(); s.sp.shrink_to_fit();
                cusparseStatus_t st=cusparseCreateSlicedEll(&matD,n,n,nnz,(size_t)s.padded,
                    slice,d_sp,d_sc,d_sv,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_32I,
                    CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F);
                if (st!=CUSPARSE_STATUS_SUCCESS) {
                    vr.supported=false; vr.status="CREATE_NOT_SUPPORTED";
                    vr.pre_status="cusparseCreateSlicedEll "+cs_name(st);
                    abort_variant=true;
                }
            }
        }
        cusparseDnVecDescr_t vX=NULL,vY=NULL;
        void* buf=NULL;
        cusparseSpMVAlg_t alg=CUSPARSE_SPMV_CSR_ALG1;
        double alpha_=1.0,beta_=0.0;
        std::function<void()> one;
        if (!abort_variant) {
            cs_ok(cusparseCreateDnVec(&vX,n,d_xv,CUDA_R_64F),"DnVecX");
            cs_ok(cusparseCreateDnVec(&vY,n,d_y,CUDA_R_64F),"DnVecY");
            if (fmt==0) alg=vr.name.find("ALG1")!=std::string::npos?
                CUSPARSE_SPMV_CSR_ALG1:CUSPARSE_SPMV_CSR_ALG2;
            else if (fmt==1) alg=vr.name.find("ALG1")!=std::string::npos?
                CUSPARSE_SPMV_COO_ALG1:CUSPARSE_SPMV_COO_ALG2;
            else alg=CUSPARSE_SPMV_SELL_ALG1;
            size_t bufsz=0;
            cusparseStatus_t bst=cusparseSpMV_bufferSize(h,CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha_,matD,vX,&beta_,vY,CUDA_R_64F,alg,&bufsz);
            if (bst!=CUSPARSE_STATUS_SUCCESS) {
                vr.supported=false; vr.status="BUFFERSIZE_NOT_SUPPORTED";
                vr.pre_status="cusparseSpMV_bufferSize "+cs_name(bst);
                abort_variant=true;
            } else {
                vr.buffer_bytes=(long long)bufsz;
                if (bufsz) CUDA_OK(cudaMalloc(&buf,bufsz));
                if (pre) {
                    double p0=now_ms();
                    cusparseStatus_t ps=cusparseSpMV_preprocess(h,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha_,matD,vX,&beta_,vY,
                        CUDA_R_64F,alg,buf);
                    CUDA_OK(cudaDeviceSynchronize());
                    vr.pre_ms=now_ms()-p0;
                    vr.pre_status=cs_name(ps); vr.pre_str=cs_str(ps);
                    if (ps!=CUSPARSE_STATUS_SUCCESS) {
                        vr.supported=false; vr.status="PREPROCESS_NOT_SUPPORTED";
                        abort_variant=true;
                    }
                } else vr.pre_status="not_requested";
            }
        }
        if (!abort_variant) {
            vr.setup_ms=now_ms()-t_setup0;
            one=[&](){
                cs_ok(cusparseSpMV(h,CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha_,matD,vX,
                    &beta_,vY,CUDA_R_64F,alg,buf),"SpMV");
            };
            one(); CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemcpy(y_host.data(),d_y,(size_t)n*sizeof(double),cudaMemcpyDeviceToHost));
            const double* y_chk=y_host.data();
            if (permuted) {
                vectorRecover(n,y_host.data(),y_ro.data(),reorderList.data());
                y_chk=y_ro.data();
            }
            VerifyStat vs=verify_rows(n,y_chk,y_ref,s_row);
            vr.passed=vs.passed; vr.max_abs=vs.max_abs; vr.max_frac=vs.max_frac;
            vr.norm_l2=vs.norm_l2; vr.fail_row=vs.fail_row;
            if (!vs.passed) { vr.status="FAILED_CHECK"; vr.supported=true; }
            else {
                run_batched(vr,one);
                if (vr.status.empty()) vr.status="OK";
            }
        }
        if (matD) cusparseDestroySpMat(matD);
        if (vX) cusparseDestroyDnVec(vX);
        if (vY) cusparseDestroyDnVec(vY);
        if (buf) cudaFree(buf);
        if (d_sp) cudaFree(d_sp);
        if (d_sc) cudaFree(d_sc);
        if (d_sv) cudaFree(d_sv);
        cusparseDestroy(h);
    };

    // EHYB-family variants (EHYB, GX, EHYB_v2)
    auto run_ehyb_family=[&](VariantResult& vr){
        bool win = vr.name=="EHYB"||vr.name=="EHYB_v2"||vr.name=="GX_plain_L2x";
        double t_s=now_ms();
        std::function<void()> one;
        int gx_mode = GX_PLAIN;
        if (vr.name=="EHYB"||vr.name=="EHYB_noL2") {
            one=[&](){ ehybSpMV(&ehyb_d,NULL,d_xp,d_y); };
        } else if (vr.name=="EHYB_v2"||vr.name=="EHYB_v2_noL2") {
            if (ehyb_v2_setup(&ehyb_d)!=0) jfail("ehyb_v2_setup failed",2);
            // one-time reset; steady state resets inside vecReorderER_v2
            CUDA_OK(cudaMemsetAsync(ehyb_d.warpIdxER_d,0,sizeof(int)));
            one=[&](){ ehyb_v2_call(&ehyb_d,d_xp,d_y); };
        } else {
            if (vr.name=="GX_plain"||vr.name=="GX_plain_L2x") gx_mode=GX_PLAIN;
            else if (vr.name=="GX_ldg") gx_mode=GX_LDG;
            else if (vr.name=="GX_ptx_ca") gx_mode=GX_CA;
            else if (vr.name=="GX_ptx_cg") gx_mode=GX_CG;
            else if (vr.name=="GX_ptx_cs") gx_mode=GX_CS;
            else if (vr.name=="GX_prefetch") gx_mode=GX_PREFETCH;
            else { vr.supported=false; vr.status="UNKNOWN_VARIANT"; return; }
            one=[&](){
                CUDA_OK(cudaMemsetAsync(ehyb_d.warpIdxER_d,0,sizeof(int)));
                gx_matrixVector(&ehyb_d,d_xp,d_y,gx_mode);
            };
        }
        if (win) set_window(d_xp);
        vr.setup_ms=now_ms()-t_s;
        one(); CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(y_ro.data(),d_y,(size_t)n*sizeof(double),cudaMemcpyDeviceToHost));
        vectorRecover(n,y_ro.data(),y_host.data(),reorderList.data());
        VerifyStat vs=verify_rows(n,y_host.data(),y_ref,s_row);
        vr.passed=vs.passed; vr.max_abs=vs.max_abs; vr.max_frac=vs.max_frac;
        vr.norm_l2=vs.norm_l2; vr.fail_row=vs.fail_row;
        if (!vs.passed) { vr.status="FAILED_CHECK"; return; }
        run_batched(vr,one);
        vr.status="OK";
    };

    // ---- iterate ------------------------------------------------------------
    for (size_t vi=0; vi<order.size(); vi++) {
        std::string vname=order[vi];
        VariantResult vr; vr.name=vname;
        if (!remaining(0)) { free_natural();
            M.ci.clear(); M.ci.shrink_to_fit(); M.v.clear(); M.v.shrink_to_fit(); }
        if (!remaining(1)) { free_perm();
            rpB.clear(); rpB.shrink_to_fit(); ciB.clear(); ciB.shrink_to_fit();
            vB.clear(); vB.shrink_to_fit(); }

        if (vname=="CSR_ALG1"||vname=="CSR_ALG2") {
            run_cusparse(vr,0,0,false,false);
        } else if (vname=="CSR_ALG1_pre"||vname=="CSR_ALG2_pre") {
            run_cusparse(vr,0,0,false,true);
        } else if (vname=="COO_ALG1"||vname=="COO_ALG2"||vname=="COO_ALG1_pre"||vname=="COO_ALG2_pre") {
            run_cusparse(vr,1,0,false,vname.find("_pre")!=std::string::npos);
        } else if (vname.rfind("SELL_",0)==0) {
            run_cusparse(vr,2,atoi(vname.c_str()+5),false,vname.find("_pre")!=std::string::npos);
        } else if (vname.rfind("R_CSR_",0)==0) {
            run_cusparse(vr,0,0,true,true);
        } else if (vname.rfind("R_SELL_",0)==0) {
            run_cusparse(vr,2,atoi(vname.c_str()+7),true,false);
        } else if (vname=="CSR_L2x") {
            VariantResult* best=NULL;
            const char* dep[4]={"CSR_ALG1","CSR_ALG2","CSR_ALG1_pre","CSR_ALG2_pre"};
            for (int k=0;k<4;k++) {
                VariantResult* p=find_result(dep[k]);
                if (p&&p->timed&&(!best||p->median_ms<best->median_ms)) best=p;
            }
            if (!best&&a.mode=="check")
                for (int k=0;k<4;k++) {
                    VariantResult* p=find_result(dep[k]);
                    if (p&&p->passed) { best=p; break; }
                }
            if (!best) { vr.supported=false; vr.status="DEPENDENCY_NOT_MEASURED"; }
            else {
                vr.depends_on=best->name;
                set_window(d_x);
                run_cusparse(vr,0,0,false,best->name.find("_pre")!=std::string::npos);
                clear_window();
            }
        } else if (is_ehyb_name(vname)) {
            run_ehyb_family(vr);
            if (window_active) clear_window();
        } else {
            vr.supported=false; vr.status="UNKNOWN_VARIANT";
        }
        vr.ran=true;
        if (window_active) clear_window();
        results.push_back(vr);
        processed++;
    }

    if (any_ehyb) ehybFreeDevice(&ehyb_d,biasIdxBlock_d);
    cudaFree(d_x); cudaFree(d_xp); cudaFree(d_y);
    free_natural(); free_perm();

    // ---- emit variant records -------------------------------------------------
    fprintf(J,"  \"variants\": [\n");
    for (size_t i=0;i<results.size();i++) {
        VariantResult& vr=results[i];
        fprintf(J,"    {\"name\":\"%s\",\"status\":\"%s\",\"supported\":%s,\"check_passed\":%s,"
                  "\"preprocess_status\":\"%s\",\"preprocess_detail\":\"%s\",\"preprocess_ms\":%.3f,"
                  "\"setup_ms\":%.2f,\"upload_ms\":%.2f,\"workspace_bytes\":%lld,"
                  "\"sell_padded_entries\":%lld,\"calls_per_batch\":%d,"
                  "\"max_abs_err\":%.6e,\"max_frac_allowance\":%.6e,\"rel_l2_err\":%.6e,"
                  "\"fail_row\":%lld,\"depends_on\":\"%s\",\"batches_ms\":[",
                vr.name.c_str(),vr.status.c_str(),vr.supported?"true":"false",
                vr.passed?"true":"false",vr.pre_status.c_str(),vr.pre_str.c_str(),
                vr.pre_ms,vr.setup_ms,vr.upload_ms,vr.buffer_bytes,vr.padded,
                vr.calls_per_batch,vr.max_abs,vr.max_frac,vr.norm_l2,vr.fail_row,
                vr.depends_on.c_str());
        for (size_t k=0;k<vr.batch_ms.size();k++)
            fprintf(J,"%s%.6f",k?",":"",vr.batch_ms[k]);
        fprintf(J,"],\"median_ms\":%.6f}%s\n",vr.median_ms,
                i+1<results.size()?",":"");
    }
    fprintf(J,"  ],\n  \"ok\": true\n}\n");
    fflush(J); fclose(J); J=NULL;
    fprintf(stderr,"R2_BENCH OK %s %s (%zu variants)\n",a.name.c_str(),a.mode.c_str(),results.size());
    return 0;
}
