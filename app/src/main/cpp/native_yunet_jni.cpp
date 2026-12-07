#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <vector>
#include "facedetectcnn.h"

namespace {
std::mutex g_detector_mutex;
}

extern "C"
JNIEXPORT jfloatArray JNICALL
Java_com_sleepmate_app_YuNetNative_nativeDetect(
        JNIEnv* env, jobject,
        jintArray argb_pixels, jint width, jint height) {
    if (argb_pixels == nullptr || width <= 0 || height <= 0) return env->NewFloatArray(0);
    const int64_t count64 = static_cast<int64_t>(width) * height;
    if (count64 <= 0 || count64 > 12000000 || env->GetArrayLength(argb_pixels) < count64) {
        return env->NewFloatArray(0);
    }

    jint* pixels = env->GetIntArrayElements(argb_pixels, nullptr);
    if (pixels == nullptr) return env->NewFloatArray(0);

    const size_t pixel_count = static_cast<size_t>(count64);
    std::vector<unsigned char> bgr(pixel_count * 3);
    for (size_t i = 0; i < pixel_count; ++i) {
        const uint32_t argb = static_cast<uint32_t>(pixels[i]);
        bgr[i * 3] = static_cast<unsigned char>(argb & 0xff);
        bgr[i * 3 + 1] = static_cast<unsigned char>((argb >> 8) & 0xff);
        bgr[i * 3 + 2] = static_cast<unsigned char>((argb >> 16) & 0xff);
    }
    env->ReleaseIntArrayElements(argb_pixels, pixels, JNI_ABORT);

    std::vector<unsigned char> result(FACEDETECTION_RESULT_BUFFER_SIZE);
    int* detections = nullptr;
    {
        // Upstream model parameters are initialized through shared global state.
        std::lock_guard<std::mutex> lock(g_detector_mutex);
        detections = facedetect_cnn(result.data(), bgr.data(), width, height, width * 3);
    }

    const int face_count = detections ? std::max(0, std::min(detections[0], 1024)) : 0;
    const jsize output_size = static_cast<jsize>(1 + face_count * 15);
    jfloatArray output = env->NewFloatArray(output_size);
    if (output == nullptr) return nullptr;

    std::vector<jfloat> values(static_cast<size_t>(output_size), 0.0f);
    values[0] = static_cast<jfloat>(face_count);
    for (int i = 0; i < face_count; ++i) {
        const short* face = reinterpret_cast<const short*>(detections + 1) +
                FACEDETECTION_RESULT_STRIDE_SHORTS * i;
        const size_t offset = 1 + static_cast<size_t>(i) * 15;
        values[offset] = static_cast<jfloat>(face[0]) / 100.0f;
        for (int field = 1; field < 15; ++field) {
            values[offset + field] = static_cast<jfloat>(face[field]);
        }
    }
    env->SetFloatArrayRegion(output, 0, output_size, values.data());
    return output;
}
