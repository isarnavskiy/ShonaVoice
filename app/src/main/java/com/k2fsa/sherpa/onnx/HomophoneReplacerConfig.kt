// From k2-fsa/sherpa-onnx v1.12.29, sherpa-onnx/kotlin-api/HomophoneReplacerConfig.kt (Apache License 2.0).
// Keep in sync with the bundled libsherpa-onnx-jni.so: the native code reads these fields by name.
package com.k2fsa.sherpa.onnx

data class HomophoneReplacerConfig(
    var dictDir: String = "", // unused
    var lexicon: String = "",
    var ruleFsts: String = "",
)
