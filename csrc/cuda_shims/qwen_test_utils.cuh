#pragma once
#include "qwen_common.cuh"
#include <bit>
#include <algorithm>
#include <cmath>
#include <vector>

namespace qwen_test {

inline uint16_t bf16(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    return static_cast<uint16_t>((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}
inline float from_bf16(uint16_t value) {
    return std::bit_cast<float>(static_cast<uint32_t>(value) << 16);
}
inline float fp8(uint8_t value) {
    const int exponent=(value>>3)&15;
    const int mantissa=value&7;
    if(exponent==15&&mantissa==7)return __builtin_nanf("");
    const float number=exponent==0?std::ldexp(static_cast<float>(mantissa),-9):std::ldexp(static_cast<float>(8+mantissa),exponent-10);
    return value&0x80?-number:number;
}
template<typename T>
struct Buffer {
    T* ptr=nullptr;
    size_t count=0;
    Buffer()=default;
    explicit Buffer(size_t n):count(n){cudaMalloc(reinterpret_cast<void**>(&ptr),n*sizeof(T));}
    ~Buffer(){if(ptr)cudaFree(ptr);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};
template<typename T>
cudaError_t fill(Buffer<T>& b,const std::vector<T>& v){return cudaMemcpy(b.ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice);}
template<typename T>
cudaError_t get(const Buffer<T>& b,std::vector<T>& v){v.resize(b.count);return cudaMemcpy(v.data(),b.ptr,b.count*sizeof(T),cudaMemcpyDeviceToHost);}
inline void max_diff(float* trace, size_t idx, float a, float b){trace[idx]=std::max(trace[idx],std::fabs(a-b));}
} // namespace qwen_test
