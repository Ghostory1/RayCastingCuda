#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>

inline void checkCuda(cudaError_t result, const char* func, const char* file, int line)
{
	if (result != cudaSuccess)
	{
		std::cerr << "CUDA error = " << static_cast<unsigned int>(result)
			<< " (" << cudaGetErrorString(result) << ") at"
			<< file << ":" << line << " '" << func << "'\n";
		cudaDeviceReset();
		std::exit(99);
	}
}

#define checkCudaErrors(val) checkCuda((val), #val, __FILE__, __LINE__)
