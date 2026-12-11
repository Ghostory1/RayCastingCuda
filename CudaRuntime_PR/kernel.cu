
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include "checkCuda.h"
#include <fstream>
__global__ void render(float* frameBuffer, int maxX, int maxY)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    if (i >= maxX || j >= maxY) return;

    int pixelIndex = j * maxX * 3 + i * 3;
    frameBuffer[pixelIndex + 0] = float(i) / float(maxX);
    frameBuffer[pixelIndex + 1] = float(j) / float(maxY);
    frameBuffer[pixelIndex + 2] = 0.2f;
}
int main()
{
    const int imageWidth = 1440;
    const int imageHeight = 720;

    const int blockWidth = 8;
    const int blockHeight = 8;

    dim3 threads(blockWidth, blockHeight);
    dim3 blocks(
        (imageWidth + blockWidth - 1) / blockWidth,
        (imageHeight + blockHeight - 1) / blockHeight
    );

    float* frameBuffer = nullptr;
    size_t frameBufferSize = 3 * size_t(imageWidth) * size_t(imageHeight) * sizeof(float);
    checkCudaErrors(cudaMallocManaged((void**) & frameBuffer, frameBufferSize));

    render << <blocks, threads >> > (frameBuffer, imageWidth, imageHeight);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    std::ofstream outFile("output.ppm");
    outFile << "P3\n" << imageWidth << " " << imageHeight << "\n255\n";

    for (int j = imageHeight - 1; j >= 0; --j)
    {
        for (int i = 0; i < imageWidth; ++i)
        {
            size_t pixelIndex = size_t(j) * size_t(imageWidth) * 3 + size_t(i) * 3;
            int ir = int(255.99f * frameBuffer[pixelIndex + 0]);
            int ig = int(255.99f * frameBuffer[pixelIndex + 1]);
            int ib = int(255.99f * frameBuffer[pixelIndex + 2]);
            outFile << ir << " " << ig << " " << ib << "\n";
        }
    }

    outFile.close();

    checkCudaErrors(cudaFree(frameBuffer));

    return 0;
}