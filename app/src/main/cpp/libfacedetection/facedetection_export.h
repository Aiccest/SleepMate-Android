#pragma once
#if defined(_WIN32)
#define FACEDETECTION_EXPORT __declspec(dllexport)
#else
#define FACEDETECTION_EXPORT __attribute__((visibility("default")))
#endif
