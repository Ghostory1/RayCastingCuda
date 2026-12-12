
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include "checkCuda.h"
#include "Vec3.h"
#include <fstream>
__global__ void render(Color* frameBuffer, int maxX, int maxY)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    if (i >= maxX || j >= maxY) return;

    int pixelIndex = j * maxX + i;
    frameBuffer[pixelIndex] = Color(
        double(i) / double(maxX),
        double(j) / double(maxY),
        0.2);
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

    Color* frameBuffer = nullptr;
    size_t numPixels = size_t(imageWidth) * size_t(imageHeight);
    size_t frameBufferSize = numPixels * sizeof(Color);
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
            size_t pixelIndex = size_t(j) * size_t(imageWidth) + size_t(i);
            Color col = frameBuffer[pixelIndex];
            int ir = int(255.99f * col.X());
            int ig = int(255.99f * col.Y());
            int ib = int(255.99f * col.Z());
            outFile << ir << " " << ig << " " << ib << "\n";
        }
    }

    outFile.close();

    checkCudaErrors(cudaFree(frameBuffer));

    return 0;
}