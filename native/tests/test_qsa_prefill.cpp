#include "tokspur/qsa_prefill_plan.hpp"
#include "tokspur/qsa_prefill.hpp"
#include "tokspur/gguf.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace tokspur;
uint64_t checks=0;
void need(bool b,const char* why) {++checks;if(!b)throw std::runtime_error(why);}
template<class T> std::vector<T> read(MetalGraph& g,GpuView v) {
    const auto bytes=g.read(v);std::vector<T> out(bytes.size()/sizeof(T));std::memcpy(out.data(),bytes.data(),bytes.size());return out;
}
struct Fixture {
    MetalGraph& g;std::mt19937 random{443};std::vector<GpuView> owned;
    explicit Fixture(MetalGraph& graph):g(graph) {}
    ~Fixture(){try{g.abort();}catch(const FormatError&){}for(auto v:owned)g.release(v);}
    std::vector<float> data(size_t n) {std::vector<float> v(n);for(auto& x:v)x=float(int(random()%31)-15)*0.03125f;return v;}
    GpuView floats(std::span<const float> x,bool immutable=true) {auto v=g.upload(std::as_bytes(x),"generated QSA data",immutable);owned.push_back(v);return v;}
    GpuView zero(uint64_t n) {auto v=g.zeros(n,"generated QSA output");owned.push_back(v);return v;}
    void fill(GpuView v) {const auto x=data(v.bytes/4);g.write(v,std::as_bytes(std::span(x)));}
};
void scalar_projected(MetalGraph& g,const QsaWeights& w,const QsaScratch& s,const QsaCache& c,GpuView sum,GpuView next,
    QsaPrefillProjections raw,uint32_t row,GpuView out,uint32_t position,QsaShape shape,QsaPolicy p) {
    const uint32_t q=shape.query_heads*shape.head_width,k=shape.kv_heads*shape.head_width,iq=shape.index_heads*shape.index_width;
    const auto input=[&](GpuRowsF32 source){return g.slice(source.view,uint64_t(row)*source.stride_bytes,source.columns*4ull);};
    g.split_query_gate(input(raw.packed),s.query,s.gate,shape.query_heads,shape.head_width,p.packing);
    g.rms(s.query,w.query_gains,s.normalized_query,shape.head_width,p.rms_epsilon);g.rms(input(raw.key),w.key_gains,s.normalized_key,shape.head_width,p.rms_epsilon);
    g.rms(input(raw.index_query),w.index_query_gains,s.normalized_index_query,shape.index_width,p.rms_epsilon);
    g.rotary(s.normalized_query,w.frequencies,s.rotary_query,shape.query_heads,shape.head_width,position,p.rotary_pairs);
    g.rotary(s.normalized_key,w.frequencies,s.rotary_key,shape.kv_heads,shape.head_width,position,p.rotary_pairs);
    g.rotary(s.normalized_index_query,w.frequencies,s.rotary_index_query,shape.index_heads,shape.index_width,position,p.rotary_pairs);
    g.store_bf16(s.rotary_key,g.slice(c.keys,uint64_t(position)*k*2,k*2));g.store_bf16(input(raw.value),g.slice(c.values,uint64_t(position)*k*2,k*2));
    g.index_accumulate(sum,input(raw.index_key),next,s.pooled,position,4);const uint32_t blocks=(position+1)/4;
    if((position+1)%4==0){g.rms(s.pooled,w.index_key_gains,s.normalized_index_key,shape.index_width,p.rms_epsilon);
        g.rotary(s.normalized_index_key,w.frequencies,s.rotary_index_key,1,shape.index_width,position+1-4,p.rotary_pairs);
        g.store_bf16(s.rotary_index_key,g.slice(c.index_keys,uint64_t(blocks-1)*shape.index_width*2,shape.index_width*2));}
    if(blocks>shape.token_budget/4){g.index_scores(s.rotary_index_query,c.index_keys,s.scores,shape.index_heads,shape.index_width,blocks);
        g.select_blocks(s.scores,s.selected_ids,s.selection,blocks,shape.token_budget/4);}
    g.sparse_attention(s.rotary_query,c.keys,c.values,s.selected_ids,s.attention,position+1,shape);g.multiply(s.attention,s.gate,out,true);
    static_cast<void>(q);static_cast<void>(iq);
}
void connected(MetalGraph& g,QsaShape shape,uint32_t base,uint32_t n,QsaPolicy policy,bool ties) {
    std::cerr<<"QSA case base="<<base<<" rows="<<n<<" heads="<<shape.query_heads<<" kv_heads="<<shape.kv_heads<<" width="<<shape.head_width<<" index_heads="<<shape.index_heads<<" index_width="<<shape.index_width<<" budget="<<shape.token_budget<<" packing="<<uint32_t(policy.packing)<<" rotary="<<uint32_t(policy.rotary_pairs)<<" ties="<<ties<<'\n';
    Fixture f{g};const uint32_t q=shape.query_heads*shape.head_width,iw=shape.index_width,k=shape.kv_heads*shape.head_width;
    const auto plan=qsa_prefill_plan(base,n,n,shape);
    std::vector<float> serial_norm_key(uint64_t(n)*k),serial_rope_key(serial_norm_key.size()),serial_pool(uint64_t(plan.pool_count)*iw),serial_norm_pool(serial_pool.size()),serial_rope_pool(serial_pool.size());
    const auto scratch=allocate_qsa_prefill_scratch(g,shape,n);const auto single=allocate_qsa_scratch(g,shape);
    const auto c=allocate_qsa_cache(g,shape),serial=allocate_qsa_cache(g,shape);
    const auto accepted=f.floats(base%4?f.data(iw):std::vector<float>(iw),false),candidate=f.zero(iw*4),a=f.zero(iw*4),b=f.zero(iw*4);
    const auto raw=qsa_prefill_projection_rows(scratch,n);
    for(auto v:{raw.packed.view,raw.key.view,raw.value.view,raw.index_query.view,raw.index_key.view})f.fill(v);
    if(ties){const std::vector<float> zero(raw.index_query.view.bytes/4);g.write(raw.index_query.view,std::as_bytes(std::span(zero)));}
    QsaWeights w{};w.query_gains=f.floats(std::vector<float>(shape.head_width,1));w.key_gains=w.query_gains;
    w.index_query_gains=f.floats(std::vector<float>(iw,1));w.index_key_gains=w.index_query_gains;
    w.frequencies=f.floats(rotary_frequencies(shape.rotary_width,10000));
    for(size_t cache_index=0;cache_index<3;++cache_index){const auto v=c.views()[cache_index];std::vector<uint16_t> x(v.bytes/2);
        for(auto& e:x)e=finite_bf16(float(int(f.random()%31)-15)*0.03125f);
        const uint64_t future=cache_index==2?uint64_t((base+n)/4)*iw:uint64_t(base+n)*shape.kv_heads*shape.head_width;
        std::fill(x.begin()+future,x.end(),uint16_t(0x7f80));g.write(v,std::as_bytes(std::span(x)));}
    const auto oldk=g.read(c.keys),oldv=g.read(c.values),oldi=g.read(c.index_keys),oldsum=g.read(accepted);
    g.write(serial.keys,oldk);g.write(serial.values,oldv);g.write(serial.index_keys,oldi);g.write(a,oldsum);
    const auto reference=f.zero(uint64_t(n)*q*4);GpuView current=a,next=b;
    for(uint32_t row=0;row<n;++row){g.begin();scalar_projected(g,w,single,serial,current,next,raw,row,g.slice(reference,uint64_t(row)*q*4,q*4),base+row,shape,policy);
        static_cast<void>(g.submit());std::swap(current,next);
        const auto nk=read<float>(g,single.normalized_key),rk=read<float>(g,single.rotary_key);
        std::copy(nk.begin(),nk.end(),serial_norm_key.begin()+uint64_t(row)*k);std::copy(rk.begin(),rk.end(),serial_rope_key.begin()+uint64_t(row)*k);
        if((base+row+1)%4==0){const auto pool=(base+row+1)/4-1-plan.first_pool;
            for(const auto& [source,dest]:std::array{std::pair{single.pooled,&serial_pool},std::pair{single.normalized_index_key,&serial_norm_pool},std::pair{single.rotary_index_key,&serial_rope_pool}}){
                const auto values=read<float>(g,source);std::copy(values.begin(),values.end(),dest->begin()+uint64_t(pool)*iw);}}
    }
    const auto allocations=g.memory().allocations;
    g.begin();const auto output=encode_qsa_prefill_projected(g,w,scratch,c,accepted,candidate,base,n,shape,policy);const auto batch=g.submit();
    need(batch.dispatches==qsa_prefill_projected_dispatches(base,n,shape),"QSA projected dispatch count mismatch");
    need(g.memory().allocations==allocations,"QSA allocated inside batch");
    need(g.read(accepted)==oldsum,"QSA changed accepted partial sum");
    const auto stage_difference=[&](const char* name,GpuView actual,std::span<const float> expected,uint32_t row,uint32_t width,uint32_t focus){
        const auto got=read<float>(g,g.slice(actual,uint64_t(row)*width*4,uint64_t(width)*4));
        std::cerr<<"stage_focus="<<name<<" row="<<row<<" channel="<<focus<<" expected="<<expected[focus]<<" actual="<<got[focus]<<" expected_bits="<<std::hex<<std::bit_cast<uint32_t>(expected[focus])<<" actual_bits="<<std::bit_cast<uint32_t>(got[focus])<<std::dec<<'\n';
        for(uint32_t channel=0;channel<width;++channel)if(std::bit_cast<uint32_t>(got[channel])!=std::bit_cast<uint32_t>(expected[channel])){
            std::cerr<<"stage="<<name<<" row="<<row<<" channel="<<channel<<" expected="<<expected[channel]<<" actual="<<got[channel]<<" expected_bits="<<std::hex<<std::bit_cast<uint32_t>(expected[channel])<<" actual_bits="<<std::bit_cast<uint32_t>(got[channel])<<std::dec<<'\n';return;}
        std::cerr<<"stage="<<name<<" row="<<row<<" exact\n";
    };
    for(size_t cache_index=0;cache_index<3;++cache_index){const auto actual=read<uint16_t>(g,c.views()[cache_index]),expected=read<uint16_t>(g,serial.views()[cache_index]);
        if(actual!=expected){const auto at=size_t(std::mismatch(actual.begin(),actual.end(),expected.begin()).first-actual.begin());
            const uint32_t width=cache_index==2?iw:k,global_row=uint32_t(at/width),channel=uint32_t(at%width);
            std::cerr<<"cache="<<(cache_index==0?"key":cache_index==1?"value":"pooled_index")<<" element="<<at<<" global_row="<<global_row<<" channel="<<channel<<" expected_bf16="<<std::hex<<expected[at]<<" actual_bf16="<<actual[at]<<std::dec<<" expected_value="<<read_bf16(expected[at])<<" actual_value="<<read_bf16(actual[at])<<'\n';
            if(cache_index==0 && global_row>=base && global_row<base+n){const auto row=global_row-base;
                stage_difference("normalized_key",scratch.normalized_key,std::span(serial_norm_key).subspan(uint64_t(row)*k,k),row,k,channel);
                stage_difference("rotary_key",scratch.rotary_key,std::span(serial_rope_key).subspan(uint64_t(row)*k,k),row,k,channel);}
            if(cache_index==2 && global_row>=plan.first_pool && global_row<plan.first_pool+plan.pool_count){const auto row=global_row-plan.first_pool;
                stage_difference("raw_pool",scratch.pools,std::span(serial_pool).subspan(uint64_t(row)*iw,iw),row,iw,channel);
                stage_difference("normalized_pool",scratch.normalized_pools,std::span(serial_norm_pool).subspan(uint64_t(row)*iw,iw),row,iw,channel);
                stage_difference("rotary_pool",scratch.rotary_pools,std::span(serial_rope_pool).subspan(uint64_t(row)*iw,iw),row,iw,channel);}
            need(false,"same raw projections changed BF16 cache bytes");}}

    need(g.read(candidate)==g.read(current),"same raw projections changed chronological FP32 partial sum");
    const auto expected=read<float>(g,reference),actual=read<float>(g,g.slice(output.view,0,uint64_t(n)*q*4));
    for(size_t i=0;i<actual.size();++i)need(std::isfinite(actual[i]) && std::abs(actual[i]-expected[i])<=3e-5f*(1+std::abs(expected[i])),"tiled attention differs from serial generated control");
    const auto outside=[&](GpuView v,const std::vector<std::byte>& before,uint64_t start,uint64_t size){const auto now=g.read(v);
        need(std::equal(before.begin(),before.begin()+start,now.begin()),"QSA modified published cache prefix");
        need(std::equal(before.begin()+start+size,before.end(),now.begin()+start+size),"QSA wrote outside declared append span");};
    outside(c.keys,oldk,plan.key_append_offset,plan.key_append_bytes);outside(c.values,oldv,plan.key_append_offset,plan.key_append_bytes);
    outside(c.index_keys,oldi,plan.index_append_offset,plan.index_append_bytes);
    const auto completed=g.read(c.keys);g.begin();static_cast<void>(encode_qsa_prefill_projected(g,w,scratch,c,accepted,candidate,base,n,shape,policy));g.abort();
    need(g.read(c.keys)==completed,"aborted unsubmitted QSA executed writes");
    // An owning caller can restore all physical tail bytes after drain. Logical clipping is not asserted as rollback.
    g.write(c.keys,oldk);g.write(c.values,oldv);g.write(c.index_keys,oldi);need(g.read(c.keys)==oldk&&g.read(c.values)==oldv&&g.read(c.index_keys)==oldi,"full physical tail restoration failed");
    release_qsa_cache(g,c);release_qsa_cache(g,serial);release_qsa_scratch(g,single);release_qsa_prefill_scratch(g,scratch);
}
void indexers(MetalGraph& g) {
    Fixture f{g};const QsaShape shape{37,4,2,8,2,8,4,4,16,4096};const uint32_t n=33;
    auto scratch=allocate_qsa_prefill_scratch(g,shape,n);QsaWeights w{};
    const auto matrix=[&](uint32_t rows){std::vector<uint16_t> data(uint64_t(rows)*shape.channels);for(auto& x:data)x=finite_bf16(float(int(f.random()%31)-15)*0.03125f);
        auto v=g.upload(std::as_bytes(std::span(data)),"generated original BF16",true);f.owned.push_back(v);return GpuMatrix{v,30};};
    w.index_query=matrix(16);w.index_key=matrix(8);const auto x=f.data(n*43);const auto input=f.floats(x),reference=f.zero(n*24*4);
    g.begin();encode_qsa_prefill_indexers(g,w,scratch,{input,n,37,43*4},shape);need(g.submit().dispatches==2,"QSA indexer dispatch count mismatch");
    for(uint32_t row=0;row<n;++row){g.begin();g.gemv(30,w.index_query.view,g.slice(input,uint64_t(row)*43*4,37*4),g.slice(reference,uint64_t(row)*24*4,16*4),37,16);
        g.gemv(30,w.index_key.view,g.slice(input,uint64_t(row)*43*4,37*4),g.slice(reference,(uint64_t(row)*24+16)*4,8*4),37,8);static_cast<void>(g.submit());}
    const auto gotq=read<float>(g,scratch.projected.index_query.view),gotk=read<float>(g,scratch.projected.index_key.view),expected=read<float>(g,reference);
    for(uint32_t r=0;r<n;++r){for(uint32_t c=0;c<16;++c)need(std::abs(gotq[r*16+c]-expected[r*24+c])<=2e-5f*(1+std::abs(expected[r*24+c])),"BF16 query projector generated control");
        for(uint32_t c=0;c<8;++c)need(std::abs(gotk[r*8+c]-expected[r*24+16+c])<=2e-5f*(1+std::abs(expected[r*24+16+c])),"BF16 key projector generated control");}
    release_qsa_prefill_scratch(g,scratch);
}
void four_head_index_scores(MetalGraph& g) {
    Fixture f{g};
    constexpr uint32_t width = 128, query_stride = 5 * width + 3, score_stride = 7, base = 14, budget = 3;
    std::vector<float> queries(4 * query_stride, 0.0f);
    for (uint32_t row = 0; row < 4; ++row)
        for (uint32_t column = 0; column < 4 * width; ++column)
            queries[row * query_stride + column] = float(int(f.random() % 20001) - 10000) / 173.0f;
    std::vector<uint16_t> keys(4 * width);
    for (auto& key : keys)
        key = uint16_t(std::bit_cast<uint32_t>(float(int(f.random() % 1025) - 512) / 61.0f) >> 16);
    const auto key_view = g.upload(std::as_bytes(std::span(keys)), "generated index keys", true);
    f.owned.push_back(key_view);
    const auto query_view = f.floats(queries);
    const std::vector<float> sentinel(4 * score_stride, -77.f);
    const auto actual = f.floats(sentinel, false), reference = f.floats(sentinel, false);
    for (uint32_t rows : {2u, 3u, 4u}) {
        g.write(actual, std::as_bytes(std::span(sentinel)));
        g.write(reference, std::as_bytes(std::span(sentinel)));
        g.begin();
        for (uint32_t heads : {4u, 5u}) {
            const std::array buffers{query_view, key_view, heads == 4 ? actual : reference};
            g.qsa_prefill_dispatch(QsaPrefillOp::index_scores, buffers,
                {rows, base, heads, width, score_stride, query_stride, budget});
        }
        static_cast<void>(g.submit());
        need(g.read(actual) == g.read(reference), "four index heads differ from the generic path with a zero fifth head");
        const auto got = read<float>(g, actual);
        for (uint32_t row = 0; row < 4; ++row)
            for (uint32_t block = 0; block < score_stride; ++block) {
                const auto blocks = (base + row + 1) / 4;
                const bool active = row < rows && blocks > budget && block < blocks;
                need(active ? got[row * score_stride + block] >= 0.0f : got[row * score_stride + block] == -77.f,
                    "index score wrote outside its causal row or missed an active block");
            }
    }
    queries[query_stride + 3 * width + width - 1] = std::numeric_limits<float>::quiet_NaN();
    const auto bad_query = f.floats(queries);
    g.begin();
    const std::array buffers{bad_query, key_view, actual};
    g.qsa_prefill_dispatch(QsaPrefillOp::index_scores, buffers, {2, base, 4, width, score_stride, query_stride, budget});
    bool rejected = false;
    try { static_cast<void>(g.submit()); } catch (const FormatError&) { rejected = true; }
    need(rejected, "index score admitted a nonfinite dot in the fourth head");
}
// A fork after three rows of a pool. Alternating lanes put their private
// pools above/below all shared scores. An incorrect offset changes either
// the chosen IDs or the uniform-attention mean of the private labels.
void independent_branches(MetalGraph& g, uint32_t heads) {
    Fixture f{g};
    constexpr uint32_t capacity=8192, root=4095, pitch=128, rows=8, budget=512;
    const auto width=heads*256;
    const QsaShape shape{heads==24 ? 2560u : 2048u,heads,2,256,4,128,64,4,2048,capacity};
    QsaBranches branches{root,rows};
    std::vector<uint16_t> values(capacity*512), pooled(capacity/4*128);
    std::vector<float> queries(rows*512);
    const auto bf=[](float x) {return uint16_t(std::bit_cast<uint32_t>(x)>>16);};
    for (uint32_t b=0; b<root/4; ++b) pooled[b*128]=bf(1.f);
    for (uint32_t i=0; i<rows; ++i) {
        const uint32_t shift=(rows-1-i)*pitch;
        branches.end[i]=root+1+i*13;
        branches.shift[i]=shift;
        queries[i*512]=1.f;
        for (uint32_t t=root; t<branches.end[i]; ++t)
            std::fill_n(values.begin()+(t+shift)*512,512,bf(float(i+1)));
        for (uint32_t b=root/4; b<branches.end[i]/4; ++b)
            pooled[(b+shift/4)*128]=bf(i%2 ? 0.f : 2.f);
    }
    const auto upload=[&](const auto& data) {
        const auto view=g.upload(std::as_bytes(std::span(data)),"private rows",true);
        f.owned.push_back(view);
        return view;
    };
    const auto v=upload(values), idx=upload(pooled), iq=f.floats(queries);
    const auto keys=f.zero(capacity*512*2), ids=f.zero(rows*budget*4);
    const auto q=f.zero(rows*width*4), out=f.zero(rows*width*4);
    const auto base=branches.end.back()-rows;
    g.begin();
    g.nax_qsa_select_blocks(iq,idx,ids,base,rows,shape,budget,branches);
    g.nax_qsa_attention(q,keys,v,ids,out,base,rows,shape,budget,{},std::span(&branches,1));
    static_cast<void>(g.submit());
    const auto picked=read<uint32_t>(g,ids);
    const auto results=read<float>(g,out);
    for (uint32_t i=0; i<rows; ++i) {
        const uint32_t end=branches.end[i];
        const auto first=picked.begin()+i*budget;
        need(std::count_if(first,first+budget,[](auto id){return id>=root/4;})==
             (i%2 ? 0u : end/4-root/4),"wrong private pool count");
        const auto expected=float((i+1)*(i%2 ? end%4 : end-root))/float(2048+end%4);
        for (uint32_t j=0; j<width; ++j)
            need(std::abs(results[i*width+j]-expected)<1e-5f,"QSA crossed branch extents");
    }
    for (int trial=0;trial<4;++trial) {
        auto bad=branches;
        if (trial==0) bad.shift[0]=capacity;
        if (trial==1) bad.end[3]=root;
        if (trial==2) ++bad.shift[7];
        if (trial==3) --bad.count;
        g.begin();
        bool refused=false;
        try {g.nax_qsa_select_blocks(iq,idx,ids,base,rows,shape,budget,bad);}
        catch(const FormatError&){refused=true;}
        g.abort();
        need(refused,"invalid QSA branch accepted");
    }
}
void long_attention(MetalGraph& g, bool profile, uint32_t flash_capacity = 0, bool compact = false) {
    Fixture f{g};
    constexpr uint32_t rows = 65, budget = 512, width = 256;
    const uint32_t heads = flash_capacity ? 24 : 16;
    const uint32_t capacity = flash_capacity ? flash_capacity : 65536;
    const uint32_t base = flash_capacity ? capacity - 68 : 32768;
    const QsaShape shape{flash_capacity ? 2560u : 2048u, heads, 2, width, 4, 128, 64, 4, 2048, capacity, compact};
    const auto q = f.zero(rows*heads*width*4);
    const auto keys = f.zero((base+rows)*shape.kv_row_bytes());
    const auto v = f.zero(keys.bytes);
    // Write eight distinct windows near the end. A truncated block ID hits
    // zero-filled history instead of the expected window.
    constexpr uint32_t tokens = 8 * budget * 4;
    const uint32_t start = flash_capacity ? base - tokens : 0;
    std::vector<uint16_t> values(tokens*2*width);
    for (uint32_t t = 0; t < tokens; ++t) for (uint32_t h = 0; h < 2; ++h) {
        const auto label = float(1 + t / (budget * 4) + h * 8);
        std::fill_n(values.begin() + (t*2+h)*width, width, uint16_t(std::bit_cast<uint32_t>(label)>>16));
    }
    if (compact) {
        const auto empty = f.zero(2048 * 1024), chunk = f.zero(empty.bytes);
        for (uint32_t at = 0; at < tokens; at += 2048) {
            g.write(chunk, std::as_bytes(std::span(values).subspan(at * 512, 2048 * 512)));
            const auto offset = (start + at) * shape.kv_row_bytes();
            g.begin();
            g.pack_qsa_kv(empty, chunk, g.slice(keys, offset, 2048 * 800), g.slice(v, offset, 2048 * 800));
            static_cast<void>(g.submit());
        }
    } else g.write(g.slice(v, uint64_t(start)*2*width*2, values.size()*2), std::as_bytes(std::span(values)));
    std::vector<uint32_t> ids(rows*budget);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t i = 0; i < budget; ++i) ids[r*budget+i] = start/4 + r%8 * budget + i;
    const auto selected = g.upload(std::as_bytes(std::span(ids)), "sparse attention ids", true);
    f.owned.push_back(selected);
    const auto output = f.zero(rows*heads*width*4);
    for (int i = 0; i < (profile ? 11 : 1); ++i) {
        g.begin();
        g.nax_qsa_attention(q, keys, v, selected, output, base, rows, shape, budget);
        const auto ms = g.submit().gpu_ms;
        if (profile && i) std::cout << (compact ? "attention-compact," : "attention,") << i << ',' << ms << '\n';
    }
    const auto actual = read<float>(g, output);
    // Uniform scores. The zero-filled incomplete pool adds weight to the
    // denominator only. Each head and window has a distinct exact label.
    for (uint32_t r = 0; r < rows; ++r) for (uint32_t h = 0; h < heads; ++h) {
        const auto expected = float(1 + r%8 + (h/(heads/2))*8) * 2048.f / float(2048 + (r+1)%4);
        for (uint32_t i = 0; i < width; ++i)
            need(std::abs(actual[(r*heads+h)*width+i]-expected) < 1e-4f, "long QSA crossed rows or heads");
    }
}

// Encode each block number exactly as a three-digit base-128 integer.
// Every row must select the last 512 complete blocks, even at the 1M tail.
void long_index_selection(MetalGraph& g, bool profile, bool flash = false, bool compact = false) {
    constexpr uint32_t rows = 33, budget = 512, width = 128;
    for (const auto capacity : {65536u, 262144u, 524288u, 1048576u}) {
        const uint32_t base = capacity - rows - 137;
        Fixture f{g};
        const QsaShape shape{flash ? 2560u : 2048u, flash ? 24u : 16u, 2, 256, 4, width, 64, 4, 2048, capacity, compact};
        std::vector<float> queries(rows*4*width);
        std::vector<uint16_t> keys((capacity/4)*width);
        for (uint32_t b = 0; b < capacity/4; ++b) {
            for (uint32_t i = 0; i < 3; ++i) {
                const auto digit = float((b >> (7*i)) & 127u);
                keys[b*width+i] = uint16_t(std::bit_cast<uint32_t>(digit) >> 16);
            }
        }
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t i = 0; i < 3; ++i)
                queries[r*4*width+i] = float(1u << (7*i));
        }
        const auto query = f.floats(queries);
        const auto pooled = g.upload(std::as_bytes(std::span(keys)), "long index keys", true);
        f.owned.push_back(pooled);
        const auto ids = f.zero(rows*budget*4);
        for (int i = 0; i < (profile ? 11 : 1); ++i) {
            g.begin();
            g.nax_qsa_select_blocks(query, pooled, ids, base, rows, shape, budget);
            const auto ms = g.submit().gpu_ms;
            if (profile && i) std::cout << capacity << ',' << i << ',' << ms << '\n';
        }
        auto actual = read<uint32_t>(g, ids);
        for (uint32_t r = 0; r < rows; ++r) {
            auto first = actual.begin() + r*budget;
            std::sort(first, first+budget);
            const auto blocks = (base+r+1)/4;
            for (uint32_t i = 0; i < budget; ++i)
                need(first[i] == blocks-budget+i, "long QSA selected the wrong block");
        }
    }
}

// Exercise production-sized prefill stripes. Independent queries scatter
// their blocks across the history instead of hitting one contiguous window.
void sparse_profile(MetalGraph& g, uint32_t capacity, bool precision) {
    Fixture f{g};
    constexpr uint32_t rows = 2048, budget = 512, width = 24 * 256;
    const uint32_t base = capacity - rows;
    const QsaShape shape{2560, 24, 2, 256, 4, 128, 64, 4, 2048, capacity, capacity == 1048576};
    // The timing fixture has a small fixed-point alphabet. Exercise rounding
    // separately with fuller mantissas, different exponents and a row tail.
    auto sample = [&]() {
        const auto scale = int(f.random() % 12) - 10;
        return std::ldexp(float(int(f.random() % 2000001) - 1000000) / 999983.f, scale);
    };
    auto queries = [&](uint32_t n) {
        if (!precision) return f.data(n);
        std::vector<float> values(n);
        std::generate(values.begin(), values.end(), sample);
        return values;
    };
    auto bf16 = [&](uint32_t n) {
        std::vector<uint16_t> data(n);
        for (auto& x : data) {
            const float value = precision ? sample() : float(int(f.random()%255)-127)/256.f;
            x = uint16_t(std::bit_cast<uint32_t>(value) >> 16);
        }
        const auto v = g.upload(std::as_bytes(std::span(data)), "seeded sparse keys", true);
        f.owned.push_back(v);
        return v;
    };
    auto measure = [&](const char* label, GpuView result, auto encode) {
        for (int i = 0; i < 5; ++i) {
            g.begin();
            encode();
            const auto ms = g.submit().gpu_ms;
            if (i) std::cout << capacity << ',' << label << ',' << i << ',' << ms << '\n';
        }
        uint64_t hash = 14695981039346656037ull;
        for (auto x : read<uint32_t>(g, result)) hash = (hash ^ x) * 1099511628211ull;
        std::cout << capacity << ',' << label << ",hash," << hash << std::endl;
    };
    const auto iq = f.floats(queries(rows * 512)), pooled = bf16(capacity / 4 * 128);
    if (precision) {
        constexpr uint32_t tail = 33;
        const auto scores = f.zero(uint64_t(tail) * capacity);
        const std::array buffers{iq, pooled, scores};
        measure("scores", scores, [&] {
            g.qsa_prefill_dispatch(QsaPrefillOp::index_scores, buffers,
                {tail, capacity - tail, 4, 128, capacity / 4, 512, budget});
        });
        for (auto x : read<float>(g, scores)) need(std::isfinite(x), "non-finite index score");
    }
    const auto ids = f.zero(rows * budget * 4);
    measure("index", ids, [&] { g.nax_qsa_select_blocks(iq, pooled, ids, base, rows, shape, budget); });
    const auto selected = read<uint32_t>(g, ids);
    for (uint32_t r = 0; r < rows; ++r) {
        auto start = selected.begin() + r * budget;
        need(std::adjacent_find(start, start + budget, std::greater_equal<>()) == start + budget &&
             start[budget - 1] < (base + r + 1) / 4, "invalid sparse selection");
    }
    const auto q = f.floats(queries(rows * width)), output = f.zero(rows * width * 4);
    const auto keys = f.zero(uint64_t(capacity) * shape.kv_row_bytes()), values = f.zero(keys.bytes);
    const auto k = bf16(rows * 512), v = bf16(rows * 512);
    if (shape.compact_kv) {
        const auto chunk = rows * shape.kv_row_bytes();
        g.begin();
        g.pack_qsa_kv(k, v, g.slice(keys, 0, chunk), g.slice(values, 0, chunk));
        static_cast<void>(g.submit());
    }
    const auto kb = g.read(shape.compact_kv ? g.slice(keys, 0, rows * shape.kv_row_bytes()) : k);
    const auto vb = g.read(shape.compact_kv ? g.slice(values, 0, rows * shape.kv_row_bytes()) : v);
    for (uint64_t i = 0; i < keys.bytes; i += kb.size()) {
        g.write(g.slice(keys, i, kb.size()), kb);
        g.write(g.slice(values, i, vb.size()), vb);
    }
    measure("attention", output, [&] { g.nax_qsa_attention(q, keys, values, ids, output, base, rows, shape, budget); });
    for (auto x : read<float>(g, output)) need(std::isfinite(x), "non-finite sparse attention output");
}

void compare_index_selection(const char* candidate_path, const char* baseline_path) {
    constexpr uint32_t heads = 4, width = 128, budget = 512, capacity = 32768;
    constexpr uint32_t slots = ((capacity + 511) / 512) * budget, query_stride = heads * width;
    struct Selection {
        Fixture fixture;
        GpuView query, keys, scores;
        std::array<GpuView, 2> ranks, ids;
        GpuView chosen;

        Selection(MetalGraph& graph, uint32_t rows, std::span<const float> queries, std::span<const uint16_t> index_keys)
            : fixture(graph), query(fixture.floats(queries)), keys(graph.upload(std::as_bytes(index_keys), "generated index keys", true)),
              scores(fixture.zero(rows * capacity * sizeof(float))),
              ranks{fixture.zero(rows * slots * sizeof(float)), fixture.zero(rows * slots * sizeof(float))},
              ids{fixture.zero(rows * slots * sizeof(uint32_t)), fixture.zero(rows * slots * sizeof(uint32_t))},
              chosen(fixture.zero(rows * budget * sizeof(uint32_t))) {
            fixture.owned.push_back(keys);
        }
    };

    MetalGraph baseline(baseline_path, 128ull << 20), candidate(candidate_path, 128ull << 20);
    baseline.prepare_qsa_prefill();
    candidate.prepare_qsa_prefill();
    std::cout << "prefix_tokens,rows,pair,baseline_gpu_ms,candidate_gpu_ms\n";
    for (uint32_t base : {65530u, 131064u}) for (uint32_t rows : {2u, 3u, 4u}) {
        const uint32_t blocks = (base + rows) / 4;
        std::mt19937 rng(84691 + rows + width + base);
        const auto sample = [&] { return float(int(rng() % 20001) - 10000) / 4096.0f; };
        std::vector<float> queries(rows * query_stride);
        std::generate(queries.begin(), queries.end(), sample);
        std::vector<uint16_t> keys(blocks * width);
        for (auto& value : keys) value = uint16_t(std::bit_cast<uint32_t>(sample()) >> 16);
        Selection before(baseline, rows, queries, keys), after(candidate, rows, queries, keys);

        const auto run = [&](Selection& s, uint32_t repeats) {
            auto& graph = s.fixture.g;
            const auto encode = [&](QsaPrefillOp op, std::initializer_list<GpuView> buffers, const QsaPrefillParams& params) {
                graph.qsa_prefill_dispatch(op, std::span(buffers.begin(), buffers.size()), params);
            };
            graph.begin();
            for (uint32_t i = 0; i < repeats; ++i) {
                encode(QsaPrefillOp::index_scores, {s.query, s.keys, s.scores}, {rows, base, heads, width, capacity, query_stride, budget});
                encode(QsaPrefillOp::select_sort, {s.scores, s.ranks[0], s.ids[0]}, {rows, base, capacity, slots, budget});
                unsigned source = 0;
                for (uint32_t span = 512; span < blocks; span *= 2) {
                    const unsigned dest = 1 - source;
                    encode(QsaPrefillOp::select_merge, {s.ranks[source], s.ids[source], s.ranks[dest], s.ids[dest]}, {rows, base, slots, budget, span});
                    source = dest;
                }
                encode(QsaPrefillOp::select_ids, {s.ids[source], s.chosen}, {rows, base, slots, budget, budget});
            }
            const double ms = graph.submit().gpu_ms / repeats;
            need(std::isfinite(ms) && ms > 0.0, "GPU timestamp unavailable for index selection");
            return ms;
        };

        run(before, 2);
        run(after, 2);
        need(baseline.read(before.scores) == candidate.read(after.scores), "index scores differ between libraries");
        need(baseline.read(before.chosen) == candidate.read(after.chosen), "selected block IDs differ between libraries");
        for (uint32_t pair = 0; pair < 17; ++pair) {
            const bool baseline_first = pair % 2 == 0;
            const double first = run(baseline_first ? before : after, 4);
            const double second = run(baseline_first ? after : before, 4);
            std::cout << base << ',' << rows << ',' << pair << ',' << (baseline_first ? first : second) << ',' << (baseline_first ? second : first) << '\n';
        }
    }
}
// Decode on the host independently of the Metal readers. A row has 64
// 12-byte groups, then 15 literal slots and two per-head 8-bit exponent bases.
void check_compact(MetalGraph& g, GpuView packed, std::span<const uint16_t> expected) {
    const auto bytes = read<uint16_t>(g, packed);
    need(expected.size() % 512 == 0 && bytes.size() == expected.size() / 512 * 400, "compact byte count");
    for (size_t i = 0; i < expected.size(); ++i) {
        const uint16_t* row = bytes.data() + (i / 512) * 400;
        const uint16_t* group = row + (i % 512) / 8 * 6;
        const unsigned lo = (group[i / 2 % 4] >> (i % 2 * 8)) & 255;
        const unsigned exp = (group[4 + i / 4 % 2] >> (i % 4 * 4)) & 15;
        const unsigned head = (i % 512) / 256;
        const unsigned base = ((row[399] >> (head * 8)) & 255) << 7;
        const auto sign = (lo & 128) << 8;
        const auto bits = exp < 15 ? sign | (base + exp * 128) | (lo & 127)
                                   : (lo & 15) < 15 ? row[384 + (lo & 15)] : sign;
        need(bits == expected[i], "compact BF16 bit mismatch");
    }
}

void adversarial_cross_head_compact_kv(MetalGraph& g) {
    Fixture f{g};
    constexpr uint32_t rows = 65, q_heads = 24, kv_heads = 2, width = 256, budget = 512;
    uint16_t lo_bf16 = finite_bf16(0.0005f), hi_bf16 = finite_bf16(0.02f);
    if (read_bf16(lo_bf16) < 0.0005f) ++lo_bf16;
    if (read_bf16(hi_bf16) > 0.02f) --hi_bf16;
    need(hi_bf16 > lo_bf16 && (hi_bf16 - lo_bf16) >= 128, "insufficient BF16 codes in [0.0005, 0.02]");

    std::vector<float> raw_k_f32(rows * 512), raw_v_f32(rows * 512);
    std::vector<uint16_t> k_bf16(rows * 512), v_bf16(rows * 512);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t d = 0; d < 256; ++d) {
            // Head 0 (0..255): large finite activations up to 64.0f (biased exponent 133).
            const float big_v = (d == (r % 256)) ? 64.0f : (8.0f + float((d * 7 + r) % 57));
            const float big_k = (d == ((r + 13) % 256)) ? -64.0f : (4.0f + float((d * 5 + r) % 61));
            v_bf16[r * 512 + d] = finite_bf16(big_v);
            k_bf16[r * 512 + d] = finite_bf16(big_k);
            raw_v_f32[r * 512 + d] = read_bf16(v_bf16[r * 512 + d]);
            raw_k_f32[r * 512 + d] = read_bf16(k_bf16[r * 512 + d]);
        }
        // Head 1 (256..511): >= 128 distinct small finite BF16 values in [0.0005f, 0.02f].
        for (uint32_t d = 0; d < 256; ++d) {
            const uint16_t mag_bits = uint16_t(lo_bf16 + ((d * 3 + r) % uint32_t(hi_bf16 - lo_bf16 + 1)));
            const float mag = read_bf16(mag_bits);
            need(mag >= 0.0005f && mag <= 0.02f, "head 1 value fell outside [0.0005, 0.02]");
            const uint16_t v_bits = (d < 160) ? mag_bits : uint16_t(mag_bits | 0x8000u);
            const uint16_t k_bits = (d < 144) ? mag_bits : uint16_t(mag_bits | 0x8000u);
            v_bf16[r * 512 + 256 + d] = v_bits;
            k_bf16[r * 512 + 256 + d] = k_bits;
            raw_v_f32[r * 512 + 256 + d] = read_bf16(v_bits);
            raw_k_f32[r * 512 + 256 + d] = read_bf16(k_bits);
        }
        std::vector<uint16_t> head1_pos(v_bf16.begin() + r * 512 + 256, v_bf16.begin() + r * 512 + 256 + 160);
        std::sort(head1_pos.begin(), head1_pos.end());
        head1_pos.erase(std::unique(head1_pos.begin(), head1_pos.end()), head1_pos.end());
        need(head1_pos.size() >= 128, "adversarial fixture must have >= 128 distinct BF16 values in [0.0005, 0.02]");
    }

    const auto k = f.zero(rows * 1024), v = f.zero(rows * 1024);
    const auto ck = f.zero(rows * 800), cv = f.zero(rows * 800);
    g.write(k, std::as_bytes(std::span(k_bf16)));
    g.write(v, std::as_bytes(std::span(v_bf16)));
    g.begin();
    g.pack_qsa_kv(k, v, ck, cv);
    static_cast<void>(g.submit());
    check_compact(g, ck, k_bf16);
    check_compact(g, cv, v_bf16);

    // Verify fused prep_kv_compact also packs adversarial cross-head values without error.
    const auto kf = f.floats(raw_k_f32), vf = f.floats(raw_v_f32);
    const auto gains = f.floats(std::vector<float>(width, 1.0f));
    const auto freq = f.floats(rotary_frequencies(64, 1000000));
    const auto prep_k = f.zero(rows * 1024), prep_v = f.zero(rows * 1024);
    const auto prep_ck = f.zero(rows * 800), prep_cv = f.zero(rows * 800);
    g.begin();
    g.qsa_prefill_dispatch(QsaPrefillOp::prep_kv, std::array{kf, vf, gains, freq, prep_k, prep_v},
        {rows, kv_heads, width, 32, 0, 512, 512, 512, 0, std::bit_cast<uint32_t>(1e-6f), 0});
    g.qsa_prefill_dispatch(QsaPrefillOp::prep_kv, std::array{kf, vf, gains, freq, prep_ck, prep_cv},
        {rows, kv_heads, width, 32, 0, 512, 512, 512, 0, std::bit_cast<uint32_t>(1e-6f), 1});
    static_cast<void>(g.submit());
    check_compact(g, prep_ck, read<uint16_t>(g, prep_k));
    check_compact(g, prep_cv, read<uint16_t>(g, prep_v));

    // Exact single-row, Metal 3.2 partial128+reduce, and (if supported) Metal 4 NAX attention parity.
    const QsaShape shape{2560, q_heads, kv_heads, width, 4, 128, 64, 4, 2048, 32768, false};
    auto compact_shape = shape;
    compact_shape.compact_kv = true;
    const auto single_q = f.floats(f.data(q_heads * width)), single_ids = f.zero(budget * 4);
    const auto single_ref = f.zero(single_q.bytes), single_got = f.zero(single_q.bytes);
    g.begin();
    g.sparse_attention(single_q, k, v, single_ids, single_ref, rows, shape);
    g.sparse_attention(single_q, ck, cv, single_ids, single_got, rows, compact_shape);
    static_cast<void>(g.submit());
    need(g.read(single_ref) == g.read(single_got), "adversarial cross-head single-row compact attention differs");

    constexpr uint32_t stripe_n = 32, base = rows - stripe_n, max_tiles = 1;
    const auto stripe_q = f.floats(f.data(stripe_n * q_heads * width));
    const auto stripe_ids = f.zero(stripe_n * budget * 4);
    const auto partials_ref = f.zero(uint64_t(stripe_n) * q_heads * max_tiles * (width + 2) * 4);
    const auto partials_got = f.zero(partials_ref.bytes);
    const auto m32_ref = f.zero(stripe_q.bytes), m32_got = f.zero(stripe_q.bytes);
    g.begin();
    g.qsa_prefill_dispatch(QsaPrefillOp::attention_partial128, std::array{stripe_q, k, v, stripe_ids, partials_ref},
        {stripe_n, base, q_heads, kv_heads, width, 4, budget, q_heads * width, budget, max_tiles, 0});
    g.qsa_prefill_dispatch(QsaPrefillOp::attention_reduce, std::array{partials_ref, m32_ref},
        {stripe_n, base, q_heads, width, 4, budget, max_tiles, q_heads * width});
    g.qsa_prefill_dispatch(QsaPrefillOp::attention_partial128, std::array{stripe_q, ck, cv, stripe_ids, partials_got},
        {stripe_n, base, q_heads, kv_heads, width, 4, budget, q_heads * width, budget, max_tiles, 1});
    g.qsa_prefill_dispatch(QsaPrefillOp::attention_reduce, std::array{partials_got, m32_got},
        {stripe_n, base, q_heads, width, 4, budget, max_tiles, q_heads * width});
    static_cast<void>(g.submit());
    need(g.read(m32_ref) == g.read(m32_got), "adversarial cross-head Metal 3.2 partial128 compact attention differs");

    if (g.supports_metal4()) {
        const auto nax_q = f.floats(f.data(rows * q_heads * width)), nax_ids = f.zero(rows * budget * 4);
        const auto nax_ref = f.zero(nax_q.bytes), nax_got = f.zero(nax_q.bytes);
        g.begin();
        g.nax_qsa_attention(nax_q, k, v, nax_ids, nax_ref, 0, rows, shape, budget);
        g.nax_qsa_attention(nax_q, ck, cv, nax_ids, nax_got, 0, rows, compact_shape, budget);
        static_cast<void>(g.submit());
        need(g.read(nax_ref) == g.read(nax_got), "adversarial cross-head NAX compact attention differs");
    }
}

void compact_prefill_metal32_and_long(MetalGraph& g) {
    // 1. End-to-end encode_qsa_prefill_projected with compact_kv = true vs false.
    {
        Fixture f{g};
        constexpr uint32_t base = 2047, n = 33, q_dim = 24 * 256, kv_dim = 2 * 256;
        const QsaShape unpacked_shape{2560, 24, 2, 256, 4, 128, 64, 4, 2048, 4096, false};
        auto compact_shape = unpacked_shape;
        compact_shape.compact_kv = true;
        const QsaPolicy policy{QueryPacking::head_query_gate, RotaryPairs::split_half, 1e-6f};
        auto s_ref = allocate_qsa_prefill_scratch(g, unpacked_shape, n);
        auto s_cmp = allocate_qsa_prefill_scratch(g, compact_shape, n);
        auto c_ref = allocate_qsa_cache(g, unpacked_shape);
        auto c_cmp = allocate_qsa_cache(g, compact_shape);
        struct Guard {
            MetalGraph& g;
            QsaPrefillScratch sr, sc;
            QsaCache cr, cc;
            ~Guard() {
                release_qsa_cache(g, cc);
                release_qsa_cache(g, cr);
                release_qsa_prefill_scratch(g, sc);
                release_qsa_prefill_scratch(g, sr);
            }
        } guard{g, s_ref, s_cmp, c_ref, c_cmp};

        QsaWeights w{};
        w.query_gains = f.floats(std::vector<float>(256, 1.0f));
        w.key_gains = w.query_gains;
        w.index_query_gains = f.floats(std::vector<float>(128, 1.0f));
        w.index_key_gains = w.index_query_gains;
        w.frequencies = f.floats(rotary_frequencies(64, 1000000));

        uint16_t lo_bf16 = finite_bf16(0.0005f), hi_bf16 = finite_bf16(0.02f);
    if (read_bf16(lo_bf16) < 0.0005f) ++lo_bf16;
    if (read_bf16(hi_bf16) > 0.02f) --hi_bf16;
        std::vector<uint16_t> hist_k(uint64_t(base) * kv_dim), hist_v(uint64_t(base) * kv_dim), hist_i(uint64_t(base / 4) * 128);
        for (uint32_t r = 0; r < base; ++r) {
            for (uint32_t d = 0; d < 256; ++d) {
                hist_k[uint64_t(r) * kv_dim + d] = finite_bf16(float(int(f.random() % 31) - 15) * 0.0625f);
                hist_v[uint64_t(r) * kv_dim + d] = (d == 0) ? finite_bf16(64.0f) : finite_bf16(1.0f + float(d % 32));
                const uint16_t small = uint16_t(lo_bf16 + ((d * 3 + r) % uint32_t(hi_bf16 - lo_bf16 + 1)));
                hist_k[uint64_t(r) * kv_dim + 256 + d] = finite_bf16(float(int(f.random() % 31) - 15) * 0.03125f);
                hist_v[uint64_t(r) * kv_dim + 256 + d] = small;
            }
        }
        for (auto& e : hist_i) e = finite_bf16(float(int(f.random() % 31) - 15) * 0.03125f);
        g.write_bytes(c_ref.keys, 0, std::as_bytes(std::span(hist_k)));
        g.write_bytes(c_ref.values, 0, std::as_bytes(std::span(hist_v)));
        g.write_bytes(c_ref.index_keys, 0, std::as_bytes(std::span(hist_i)));
        g.write_bytes(c_cmp.index_keys, 0, std::as_bytes(std::span(hist_i)));
        g.begin();
        g.pack_qsa_kv(g.slice(c_ref.keys, 0, base * 1024), g.slice(c_ref.values, 0, base * 1024),
                      g.slice(c_cmp.keys, 0, base * 800), g.slice(c_cmp.values, 0, base * 800));
        static_cast<void>(g.submit());

        auto raw_ref = qsa_prefill_projection_rows(s_ref, n);
        auto raw_cmp = qsa_prefill_projection_rows(s_cmp, n);
        const auto packed_d = f.data(uint64_t(n) * q_dim * 2), key_d = f.data(uint64_t(n) * kv_dim);
        auto val_d = f.data(uint64_t(n) * kv_dim);
        for (uint32_t r = 0; r < n; ++r) {
            val_d[uint64_t(r) * kv_dim] = 64.0f;
            for (uint32_t d = 0; d < 256; ++d) {
                val_d[uint64_t(r) * kv_dim + 256 + d] = read_bf16(uint16_t(lo_bf16 + ((d * 5 + r) % uint32_t(hi_bf16 - lo_bf16 + 1))));
            }
        }
        const auto iq_d = f.data(uint64_t(n) * 4 * 128), ik_d = f.data(uint64_t(n) * 128);
        for (auto* r : {&raw_ref, &raw_cmp}) {
            g.write(r->packed.view, std::as_bytes(std::span(packed_d)));
            g.write(r->key.view, std::as_bytes(std::span(key_d)));
            g.write(r->value.view, std::as_bytes(std::span(val_d)));
            g.write(r->index_query.view, std::as_bytes(std::span(iq_d)));
            g.write(r->index_key.view, std::as_bytes(std::span(ik_d)));
        }
        const auto acc = f.floats(f.data(128)), cand_ref = f.zero(128 * 4), cand_cmp = f.zero(128 * 4);
        g.begin();
        const auto out_ref = encode_qsa_prefill_projected(g, w, s_ref, c_ref, acc, cand_ref, base, n, unpacked_shape, policy);
        const auto out_cmp = encode_qsa_prefill_projected(g, w, s_cmp, c_cmp, acc, cand_cmp, base, n, compact_shape, policy);
        static_cast<void>(g.submit());
        need(g.read(g.slice(out_ref.view, 0, uint64_t(n) * q_dim * 4)) ==
             g.read(g.slice(out_cmp.view, 0, uint64_t(n) * q_dim * 4)),
             "encode_qsa_prefill_projected compact KV output differs from unpacked BF16");
    }

    // 2. 1M-capacity Metal 3.2 attention_partial128 + attention_reduce compact KV 64-bit offset check.
    {
        Fixture f{g};
        constexpr uint32_t capacity = 1048576, stripe_n = 17, budget = 512, q_heads = 24, kv_heads = 2, width = 256;
        constexpr uint32_t base = capacity - 20, start = base - budget * 4, max_tiles = 17;
        const auto keys = f.zero(uint64_t(capacity) * 800), vals = f.zero(uint64_t(capacity) * 800);
        const auto empty_k = f.zero(2048 * 1024), chunk_v = f.zero(2048 * 1024);
        std::vector<uint16_t> tail_v(2048 * 512);
        for (uint32_t t = 0; t < 2048; ++t) {
            std::fill_n(tail_v.begin() + t * 512, 256, finite_bf16(32.0f));
            std::fill_n(tail_v.begin() + t * 512 + 256, 256, finite_bf16(0.00390625f));
        }
        g.write(chunk_v, std::as_bytes(std::span(tail_v)));
        g.begin();
        g.pack_qsa_kv(empty_k, chunk_v, g.slice(keys, uint64_t(start) * 800, 2048 * 800), g.slice(vals, uint64_t(start) * 800, 2048 * 800));
        static_cast<void>(g.submit());

        std::vector<uint32_t> ids(stripe_n * budget);
        for (uint32_t r = 0; r < stripe_n; ++r)
            for (uint32_t i = 0; i < budget; ++i) ids[r * budget + i] = start / 4 + i;
        const auto selected = g.upload(std::as_bytes(std::span(ids)), "1M compact selected ids", true);
        f.owned.push_back(selected);
        const auto q = f.zero(uint64_t(stripe_n) * q_heads * width * 4);
        const auto partials = f.zero(uint64_t(stripe_n) * q_heads * max_tiles * (width + 2) * 4);
        const auto out = f.zero(q.bytes);
        g.begin();
        g.qsa_prefill_dispatch(QsaPrefillOp::attention_partial128, std::array{q, keys, vals, selected, partials},
            {stripe_n, base, q_heads, kv_heads, width, 4, budget, q_heads * width, budget, max_tiles, 1});
        g.qsa_prefill_dispatch(QsaPrefillOp::attention_reduce, std::array{partials, out},
            {stripe_n, base, q_heads, width, 4, budget, max_tiles, q_heads * width});
        static_cast<void>(g.submit());
        const auto got = read<float>(g, out);
        for (uint32_t r = 0; r < stripe_n; ++r) {
            const float scale = 2048.0f / float(2048 + (base + r + 1) % 4);
            for (uint32_t h = 0; h < q_heads; ++h) {
                const float expected = ((h < 12) ? 32.0f : 0.00390625f) * scale;
                for (uint32_t d = 0; d < width; ++d)
                    need(std::abs(got[(r * q_heads + h) * width + d] - expected) <= 1e-4f * (1.0f + expected),
                        "1M Metal 3.2 partial128 compact KV read wrong offset or head base");
            }
        }
    }
}

void index_checkpoint(MetalGraph& g) {
    // Start partway into a pool. Cover an inherited partial sum, aligned
    // cuts and all three possible tail lengths after completed pools.
    Fixture f{g};
    constexpr uint32_t base=5, width=128, stride=width+4, rows=13;
    const auto data=f.data(rows*stride), prior=f.data(width);
    const auto raw=f.floats(data), accepted=f.floats(prior);
    const auto pools=f.floats(f.data((rows/4)*width),false);
    const auto before=g.read(pools);
    const auto full=f.zero(pools.bytes), candidate=f.zero(width*4), checkpoint=f.zero(width*4);
    for(uint32_t n=1;n<rows;++n){
        const uint32_t groups=(base+n)/4-base/4;
        f.fill(checkpoint);
        g.begin();
        g.qsa_prefill_dispatch(QsaPrefillOp::index_pool,std::array{raw,accepted,full,candidate},
                               {n,width,base,stride,width,groups,4});
        g.qsa_prefill_dispatch(QsaPrefillOp::index_pool,std::array{raw,accepted,pools,checkpoint},
                               {n,width,base,stride,width,groups,4,1});
        need(g.submit().dispatches==2,"unexpected index checkpoint dispatch count");
        need(g.read(checkpoint)==g.read(candidate),"index checkpoint differs from full pool sum");
        need(g.read(pools)==before,"index checkpoint rewrote a completed pool");
        auto expected=prior;
        for(uint32_t row=0;row<n;++row){
            for(uint32_t c=0;c<width;++c)expected[c]+=data[row*stride+c];
            if((base+row+1)%4==0)std::fill(expected.begin(),expected.end(),0.0f);
        }
        need(read<float>(g,checkpoint)==expected,"wrong incomplete index block");
    }
}

void reference_gain(MetalGraph& g) {
    // Compare per-row gain with two independent batches using fixed weights.
    // The mask straddles a 32-bit boundary and two partial index blocks.
    Fixture f{g};
    constexpr uint32_t n = 36, base = 1048576 - n, eps = std::bit_cast<uint32_t>(1e-6f);
    const auto q = f.floats(f.data(n * 24 * 512)), k = f.floats(f.data(n * 512));
    const auto v = f.floats(f.data(n * 512)), iq = f.floats(f.data(n * 4 * 128));
    const auto ik = f.floats(f.data(n * 128)), accepted = f.zero(128 * 4), next = f.zero(128 * 4);
    const auto freq = f.floats(rotary_frequencies(64, 1000000));
    auto gains = f.data(256);
    const auto original = f.floats(gains);
    for (uint32_t j = 0; j < 64; ++j) gains[j] *= 1.390625f;
    const auto shifted = f.floats(gains);
    const auto gate = f.zero(n * 24 * 256 * 4);
    const std::array outputs{f.zero(n * 24 * 256 * 4), f.zero(n * 800), f.zero(n * 800),
                             f.zero(n * 4 * 128 * 4), f.zero((n / 4) * 128 * 2)};
    auto run = [&](GpuView gain) {
        g.begin();
        const std::array qb{q,gain,freq,outputs[0],gate};
        const std::array kb{k,v,gain,freq,outputs[1],outputs[2]};
        const std::array iqb{iq,gain,freq,outputs[3]};
        const std::array ikb{ik,accepted,gain,freq,outputs[4],next};
        g.qsa_prefill_dispatch(QsaPrefillOp::prep_query,qb,{n,24,256,32,base,0,24*512,24*256,0,eps});
        g.qsa_prefill_dispatch(QsaPrefillOp::prep_kv,kb,{n,2,256,32,base,512,512,512,0,eps,1});
        g.qsa_prefill_dispatch(QsaPrefillOp::prep_index_query,iqb,{n,4,128,32,base,512,512,0,eps});
        g.qsa_prefill_dispatch(QsaPrefillOp::prep_index_pool,ikb,{n,128,base,128,n/4,32,0,eps});
        static_cast<void>(g.submit());
        return std::array{g.read(outputs[0]),g.read(outputs[1]),g.read(outputs[2]),g.read(outputs[3]),g.read(outputs[4])};
    };
    const auto plain = run(original), scaled = run(shifted);
    FlashReferenceRows window;
    window.end = base + n;
    for (uint32_t i = 1; i < 33; ++i) window.bits[i / 32] |= 1u << (i % 32);
    g.configure_flash_reference(window);
    const auto mixed = run(original);
    g.configure_flash_reference({});
    need(run(original) == plain, "reference gain leaked after reset");
    for (size_t channel = 0; channel < outputs.size(); ++channel) {
        const auto rows = channel == 4 ? n / 4 : n;
        const auto bytes = plain[channel].size() / rows;
        if (channel != 2) need(plain[channel] != scaled[channel], "inert reference gain control");
        for (uint32_t row = 0; row < rows; ++row) {
            const auto pos = channel == 4 ? row * 4 + 3 : row;
            const auto& expected = pos >= 3 && pos < 35 ? scaled[channel] : plain[channel];
            need(std::memcmp(mixed[channel].data() + bytes * row, expected.data() + bytes * row, bytes) == 0,
                 "reference gain changed the wrong row");
        }
    }
}

void compact_kv(MetalGraph& g) {
    Fixture f{g};
    constexpr uint32_t rows = 257;
    const auto k = f.zero(rows * 1024), v = f.zero(rows * 1024);
    const auto ck = f.zero(rows * 800), cv = f.zero(rows * 800);
    std::vector<uint16_t> data(rows * 512);
    // Every finite BF16 bit pattern, including both zero signs and subnormals.
    for (uint32_t i = 0; i < 255 * 512; ++i)
        data[i] = (i / 512 << 7) | (i & 127u) | ((i & 128u) << 8);
    for (uint32_t i = 0; i < 15; ++i) data[255 * 512 + i * 32] = 0x8001u + i;
    data[256 * 512 - 1] = 0x7f7fu;
    g.write(k, std::as_bytes(std::span(data)));
    std::reverse(data.begin(), data.end());
    g.write(v, std::as_bytes(std::span(data)));
    g.begin();
    g.pack_qsa_kv(k, v, ck, cv);
    static_cast<void>(g.submit());
    check_compact(g, cv, data);
    std::reverse(data.begin(), data.end());
    check_compact(g, ck, data);

    // The fused path must agree with the existing rounded cache, including
    // partial final threadgroups and non-zero query positions.
    const auto keys = f.floats(f.data(rows * 512)), vals = f.floats(f.data(rows * 512));
    const auto gains = f.floats(f.data(256)), freq = f.floats(rotary_frequencies(64, 1000000));
    for (auto pairs : {0u, 1u}) {
        g.begin();
        for (auto compact : {0u, 1u}) {
            const std::array buffers{keys, vals, gains, freq, compact ? ck : k, compact ? cv : v};
            g.qsa_prefill_dispatch(QsaPrefillOp::prep_kv, buffers,
                {rows, 2, 256, 32, 1048576-rows, 512, 512, 512, pairs, std::bit_cast<uint32_t>(1e-6f), compact});
        }
        static_cast<void>(g.submit());
        check_compact(g, ck, read<uint16_t>(g, k));
        check_compact(g, cv, read<uint16_t>(g, v));
        const auto query = f.floats(f.data(24 * 256)), ids = f.zero(512 * 4);
        const auto raw = f.zero(query.bytes), packed = f.zero(query.bytes);
        const QsaShape shape{2560,24,2,256,4,128,64,4,2048,32768};
        auto compact_shape = shape;
        compact_shape.compact_kv = true;
        g.begin();
        g.sparse_attention(query, k, v, ids, raw, rows, shape);
        g.sparse_attention(query, ck, cv, ids, packed, rows, compact_shape);
        static_cast<void>(g.submit());
        need(g.read(raw) == g.read(packed), "single-row compact attention differs");
        if (g.supports_metal4()) {
            constexpr uint32_t n = 65;
            const auto q = f.floats(f.data(n * 24 * 256)), selected = f.zero(n * 512 * 4);
            const auto a = f.zero(q.bytes), b = f.zero(q.bytes);
            g.begin();
            g.nax_qsa_attention(q, k, v, selected, a, rows - n, n, shape, 512);
            g.nax_qsa_attention(q, ck, cv, selected, b, rows - n, n, compact_shape, 512);
            static_cast<void>(g.submit());
            need(g.read(a) == g.read(b), "G12 compact attention differs");
        }
    }
    for (const auto bad : {0x7f80u, 0x7fc1u, 0xff80u, 0u}) {
        std::fill(data.begin(), data.end(), uint16_t(0x3f80));
        if (bad) data.back() = uint16_t(bad);
        else std::fill_n(data.begin(), 16, uint16_t(1));
        g.write(k, std::as_bytes(std::span(data)));
        g.begin();
        g.pack_qsa_kv(k, v, ck, cv);
        bool failed = false;
        try { static_cast<void>(g.submit()); } catch (const FormatError&) { failed = true; }
        need(failed, "unrepresentable KV row accepted");
    }
    adversarial_cross_head_compact_kv(g);
    std::cout << "compact BF16 round trip and attention exact\n";
}

// Compare each independent group of eight with the same causal rows in one dispatch.
// Consecutive logical rows can refer to different physical tails, even at a partial pool.
void branch_tiles(MetalGraph& g, bool compact) {
    Fixture f{g};
    constexpr uint32_t capacity = 8192, root = 4095, budget = 512, width = 24*256;
    const QsaShape shape{2560,24,2,256,4,128,64,4,2048,capacity,compact};
    const auto query = f.floats(f.data(32*width));
    const auto keys = f.zero(capacity*shape.kv_row_bytes()), vals = f.zero(keys.bytes);
    const auto raw = [&] {
        std::vector<uint16_t> values(2048*512);
        for (auto& v : values) v = finite_bf16(float(int(f.random()%79)-39)*0.03125f);
        const auto view = g.upload(std::as_bytes(std::span(values)), "generated tile", true);
        f.owned.push_back(view);
        return view;
    };
    const auto k = raw(), v = raw();
    if (compact) {
        g.begin();
        for (uint32_t start=0; start<capacity; start+=2048)
            g.pack_qsa_kv(k, v, g.slice(keys,start*800,2048*800),g.slice(vals,start*800,2048*800));
        static_cast<void>(g.submit());
    } else {
        for (uint32_t i = 0; i < capacity / 2048; ++i) {
            g.write(g.slice(keys, i * k.bytes, k.bytes), g.read(k));
            g.write(g.slice(vals, i * v.bytes, v.bytes), g.read(v));
        }
    }
    const auto ids=f.zero(32*budget*4), separate=f.zero(32*width*4), together=f.zero(separate.bytes);
    const auto cut = [&](GpuView view, uint32_t offset, uint32_t n, uint32_t cols=width) {
        return g.slice(view, offset*cols*4, n*cols*4);
    };
    for (const auto n : {9u, 13u, 16u, 17u, 23u, 24u, 25u, 31u, 32u}) {
        std::array<QsaBranches,4> tiles{};
        std::vector<uint32_t> selected(32*budget);
        uint32_t last=0;
        for (uint32_t i=0; i<n; ++i) {
            auto& tile=tiles[i/8];
            const auto end=root+1+(i*31)%79;
            tile.root=root;
            tile.end[i%8]=end;
            tile.shift[i%8]=(31-i)*96;
            ++tile.count;
            last=std::max(last,end);
            for (uint32_t b=0; b<budget; ++b)
                selected[i*budget+b]=end/4-budget+b;
        }
        g.write(ids,std::as_bytes(std::span(selected)));
        const auto batch=std::span(tiles).first((n+7)/8);
        const auto submit = [&] {
            g.nax_qsa_attention(cut(query,0,n),keys,vals,cut(ids,0,n,budget),cut(together,0,n),
                last-n,n,shape,budget,{},batch);
        };
        g.begin();
        uint32_t r=0;
        for (const auto& tile : batch) {
            auto end=*std::max_element(tile.end.begin(),tile.end.begin()+tile.count);
            g.nax_qsa_attention(cut(query,r,tile.count),keys,vals,cut(ids,r,tile.count,budget),
                cut(separate,r,tile.count),end-tile.count,tile.count,shape,budget,{},std::span(&tile,1));
            r+=tile.count;
        }
        submit();
        static_cast<void>(g.submit());
        need(g.read(cut(separate,0,n))==g.read(cut(together,0,n)),"QSA batch mixed private rows");
        for (auto trial : {0,1,2,3}) {
            const auto old=batch.back();
            if (trial==0) ++batch.back().root;
            if (trial==1) --batch.back().count;
            if (trial==2) batch.back().end[0]=root;
            if (trial==3) batch.back().shift[0]=capacity;
            bool rejected=false;
            g.begin();
            try { submit(); } catch (const FormatError&) { rejected=true; }
            g.abort();
            need(rejected,"invalid final tile accepted");
            batch.back()=old;
        }
    }
}

template<uint32_t rows> void compact_selection(MetalGraph& g) {
    Fixture f{g};
    constexpr uint32_t cap = 1048576, budget = 512;
    QsaShape shape{2560,24,2,256,4,128,64,4,2048,cap};
    std::vector<uint16_t> data(cap / 4 * 128);
    // Repeated discrete keys create equal scores across all merge levels.
    for (auto& x : data) x = finite_bf16(float(f.random() % 7) - 3.f);
    const auto keys = g.upload(std::as_bytes(std::span(data)), "repeated keys", true);
    f.owned.push_back(keys);
    auto queries = f.data(rows * 512);
    std::fill_n(queries.begin(), 512, 0.f);
    const auto q = f.floats(queries);
    const auto old_ids = f.zero(rows * budget * 4), new_ids = f.zero(old_ids.bytes);
    for (auto base : {2052u,4092u,8195u,32768u,32784u,65521u,131064u,131073u,524281u,cap-rows}) {
        g.begin();
        shape.compact_kv = false;
        // Force the original selection on eight-row slices even when
        // both storage layouts use radix selection for a long prefill.
        for (uint32_t r = 0; r < rows; r += 8) {
            const auto n = std::min(8u, rows - r);
            g.nax_qsa_select_blocks(g.slice(q, r*512*4, n*512*4), keys,
                g.slice(old_ids, r*budget*4, n*budget*4), base + r, n, shape, budget);
        }
        shape.compact_kv = true;
        g.nax_qsa_select_blocks(q, keys, new_ids, base, rows, shape, budget);
        static_cast<void>(g.submit());
        need(g.read(old_ids) == g.read(new_ids), "long prefill changed selected blocks or tie order");
    }
}

void invalid_ids(MetalGraph& g) {
    Fixture f{g};const auto query=f.floats(std::vector<float>(8)),keys=f.zero(16*8*2),values=f.zero(16*8*2),partials=f.zero(10*4);
    for(const auto bad: {std::array<uint32_t,2>{0,0},std::array<uint32_t,2>{1,0},std::array<uint32_t,2>{0,4}}) {
        const auto ids=g.upload(std::as_bytes(std::span(bad)),"bad selected ids",true);f.owned.push_back(ids);g.begin();
        const std::array buffers{query,keys,values,ids,partials};g.qsa_prefill_dispatch(QsaPrefillOp::attention_partial128,buffers,{1,15,1,1,8,4,2,8,2,1});
        bool rejected=false;try{static_cast<void>(g.submit());}catch(const FormatError&){rejected=true;}need(rejected,"duplicate/permuted/future selected ids admitted");
    }
}

void query_tail_anchor_blocks(MetalGraph& g) {
    if (!g.supports_metal4()) return;
    Fixture f{g};
    constexpr uint32_t cap = 16384, budget = 512;
    const QsaShape shape{2560,24,2,256,4,128,64,4,2048,cap,true};
    // More than 512 interior blocks have positive scores. Only a forced
    // anchor can displace one with a zero-score head or tail block.
    std::vector<uint16_t> key_data((cap / 4) * 128, finite_bf16(0.f));
    for (uint32_t b = 100; b < 650; ++b) {
        for (uint32_t d = 0; d < 128; ++d) key_data[b * 128 + d] = finite_bf16(1.f);
    }
    const auto keys = g.upload(std::as_bytes(std::span(key_data)), "anchor test keys", true);
    f.owned.push_back(keys);
    std::vector<float> q_vec(512 * 512, 1.f);
    const auto query = f.floats(q_vec);
    const auto output = f.zero(512 * budget * 4);
    constexpr uint32_t base = 8192;
    const auto select = [&](uint32_t n) {
        const auto q = g.slice(query, 0, uint64_t(n) * 512 * 4);
        const auto ids = g.slice(output, 0, uint64_t(n) * budget * 4);
        g.begin();
        g.nax_qsa_select_blocks(q, keys, ids, base, n, shape, budget);
        static_cast<void>(g.submit());
        return read<uint32_t>(g, ids);
    };
    const auto anchors = [&](std::span<const uint32_t> selected, uint32_t tails) {
        for (uint32_t r = 0; r < selected.size() / budget; ++r) {
            const auto row = selected.subspan(r * budget, budget);
            const uint32_t end = (base + r + 1u) / 4u;
            for (uint32_t i = 1; i < budget; ++i) need(row[i - 1] < row[i], "QSA IDs not strictly ascending");
            need(row[0] == 0 && row[1] == 1, "missing QSA head anchors");
            for (uint32_t i = 0; i < tails; ++i)
                need(row[budget - tails + i] == end - tails + i, "missing or non-causal QSA tail anchor");
            need(row[budget - tails - 1] < 650, "extra QSA tail anchor");
        }
    };
    for (uint32_t n : {1u, 8u, 9u, 16u, 31u, 32u, 511u, 512u}) {
        g.configure_qsa_anchor_blocks(0, 0);
        const auto plain = select(n);
        need(std::all_of(plain.begin(), plain.end(), [](uint32_t b) { return b >= 100 && b < 650; }),
             "unanchored selection displaced a positive score");
        g.configure_qsa_anchor_blocks(2, 16, 8);
        if (n <= 8) anchors(select(n), 16);
        else need(select(n) == plain, "compact anchors displaced a ranked prompt block");

        g.configure_qsa_anchor_blocks(2, 28);
        if (n == 8 || (n == 32 && qsa_nax_split_query_bf16(base, n, shape, g.qsa_nax_indexer_scratch_bytes(), 0)))
            anchors(select(n), 28);
        if (n == 512) need(select(n) == plain, "anchors changed an archive chunk");
    }
    for (auto [heads, tails, limit] : {std::array{UINT32_MAX, 1u, 8u}, std::array{2u, 16u, 0u},
                                      std::array{2u, 16u, 512u}}) {
        bool rejected = false;
        try { g.configure_qsa_anchor_blocks(heads, tails, limit); } catch (const FormatError&) { rejected = true; }
        need(rejected && g.qsa_anchor_blocks_packed() == ((2u << 16u) | 28u), "invalid anchor settings accepted");
    }
    g.configure_qsa_anchor_blocks(0, 0);
}
}
int main(int argc,char** argv){try{
    const bool precision = argc == 3 && std::string_view(argv[2]) == "--flash-precision";
    if (precision || (argc == 3 && std::string_view(argv[2]) == "--flash-sparse")) {
        MetalGraph g(argv[1], 3ull<<30);
        need(g.supports_metal4(), "sparse profile requires NAX");
        g.prepare_gdn_chunk();
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_dense_nax(true);
        g.prepare_qsa_prefill();
        for (auto n : {262144u, 524288u, 1048576u}) sparse_profile(g, n, precision);
        return 0;
    }
    if (argc == 4 && std::string_view(argv[2]) == "--index-selection-control") {
        compare_index_selection(argv[1], argv[3]);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--flash-long") {
        MetalGraph g(argv[1],3ull<<30);
        g.prepare_gdn_chunk();
        if (g.supports_metal4()) {
            g.configure_prefill_dense_f32(true);
            g.configure_prefill_dense_nax(true);
        }
        g.prepare_qsa_prefill();
        compact_kv(g);
        reference_gain(g);
        compact_prefill_metal32_and_long(g);
        if (g.supports_metal4()) {
            query_tail_anchor_blocks(g);
            {
                MetalGraph large(argv[1], 4ull << 30);
                large.configure_prefill_dense_f32(true);
                large.configure_prefill_dense_nax(true);
                large.prepare_qsa_prefill();
                query_tail_anchor_blocks(large);
            }
            compact_selection<8>(g);
            compact_selection<33>(g);
            branch_tiles(g, false);
            branch_tiles(g, true);
            long_index_selection(g, true, true);
            std::cout << "compact merge\n";
            long_index_selection(g, true, true, true);
            for (auto capacity : {262144u, 524288u, 1048576u}) {
                std::cout << "Flash-Next capacity " << capacity << std::endl;
                long_attention(g, true, capacity);
                if (capacity == 1048576) long_attention(g, true, capacity, true);
            }
        }
        std::cout << "Flash-Next long QSA checks passed: " << checks << '\n';
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--long-index") {
        MetalGraph g(argv[1],512ull<<20);
        need(g.supports_metal4(), "long index profiling requires Metal 4");
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_dense_nax(true);
        g.prepare_qsa_prefill();
        long_index_selection(g, true);
        independent_branches(g,16);
        independent_branches(g,24);
        long_attention(g, true);
        return 0;
    }
    if (argc != 2) throw std::runtime_error("usage: test-qsa_prefill metallib [--long-index | --flash-long | --flash-sparse | --flash-precision | --index-selection-control baseline.metallib]");
    for (auto context : {262144u, 524288u, 1048576u}) {
        const auto stripe = qsa_nax_indexer_stripe(context-2048, 2048, 512);
        need(stripe >= 8 && stripe % 8 == 0 && (uint64_t(context)/4)*stripe*20 <= (40ull<<20),
             "long-context index scratch");
        const auto ranked = qsa_nax_indexer_stripe(context-2048, 2048, 512, true);
        need(ranked >= 24 && ranked % 8 == 0 && (uint64_t(context)/4)*ranked*6 <= (40ull<<20),
             "radix selection scratch");
    }
    MetalGraph g(argv[1],512ull<<20);g.prepare_qsa_prefill();g.prepare_gdn_chunk();
    index_checkpoint(g);
    four_head_index_scores(g);
    indexers(g);
    if (g.supports_metal4()) {
        {
            // The 25 GiB worker reserves 2.5 GiB outside the graph. A large graph
            // budget alone must not select the long Flash-Next workspace.
            MetalGraph qwen(argv[1], (25ull << 30) - (5ull << 29));
            qwen.configure_verify_nax(true, true);
            qwen.configure_prefill_dense_f32(true);
            qwen.configure_prefill_dense_nax(true);
            need(qwen.qsa_nax_indexer_scratch_bytes() == (40ull << 20), "Qwen4 indexer plan");
            qwen.prepare_qsa_prefill();
            need(qwen.qsa_nax_indexer_scratch_bytes() == (40ull << 20), "Qwen4 indexer allocation");
            indexers(qwen);
        }
        g.configure_prefill_dense_f32(true);g.configure_prefill_dense_nax(true);g.prepare_qsa_prefill();indexers(g);
        compact_kv(g);
        query_tail_anchor_blocks(g);
        long_index_selection(g, false);
        independent_branches(g,16);
        independent_branches(g,24);
        long_attention(g, false, 131072);
        long_attention(g, false);
        g.configure_prefill_dense_nax(false);g.configure_prefill_dense_f32(false);
    }
    invalid_ids(g);
    const QsaShape small{16,4,2,8,2,8,4,4,16,8192};
    for(auto packing:{QueryPacking::head_query_gate,QueryPacking::all_queries_then_gates})for(auto rotary:{RotaryPairs::split_half,RotaryPairs::adjacent})
        for(uint32_t base:{0u,1u,2u,3u,15u,16u,17u,18u,19u,20u,2047u,4095u})connected(g,small,base,33,{packing,rotary,1e-6f},true);
    auto wide=small;wide.token_budget=2048;
    for(uint32_t base:{2047u,2048u,2049u,2050u,2051u,4095u})connected(g,wide,base,8,{QueryPacking::head_query_gate,RotaryPairs::split_half,1e-6f},false);
    connected(g,wide,2047,512,{QueryPacking::head_query_gate,RotaryPairs::split_half,1e-6f},true);
    connected(g,{16,24,2,256,4,128,64,4,2048,4096},2047,8,{QueryPacking::head_query_gate,RotaryPairs::split_half,1e-6f},false);
    std::cout<<"Generated QSA operator checks passed: "<<checks<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
