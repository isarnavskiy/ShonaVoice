// From k2-fsa/sherpa-onnx v1.12.29, sherpa-onnx/kotlin-api/FeatureConfig.kt (Apache License 2.0).
// Keep in sync with the bundled libsherpa-onnx-jni.so: the native code reads these fields by name.
package com.k2fsa.sherpa.onnx

data class FeatureConfig(
    var sampleRate: Int = 16000,
    var featureDim: Int = 80,
    var dither: Float = 0.0f
)

fun getFeatureConfig(sampleRate: Int, featureDim: Int): FeatureConfig {
    return FeatureConfig(sampleRate = sampleRate, featureDim = featureDim)
}
