// From k2-fsa/sherpa-onnx v1.12.29, sherpa-onnx/kotlin-api/QnnConfig.kt (Apache License 2.0).
// Keep in sync with the bundled libsherpa-onnx-jni.so: the native code reads these fields by name.
package com.k2fsa.sherpa.onnx

data class QnnConfig(
    var backendLib: String = "",
    var contextBinary: String = "",
    var systemLib: String = "",
)
