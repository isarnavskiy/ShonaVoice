// LiteRT-LM (the on-device AI editor) is compiled to Java 25 bytecode. The D8 that
// ships with AGP 8.7 reads class files only up to Java 24, so a newer R8/D8 is put
// on the build classpath; Gradle picks it over the bundled one.
buildscript {
    repositories {
        google()
        mavenCentral()
        maven("https://storage.googleapis.com/r8-releases/raw")
    }
    dependencies {
        classpath("com.android.tools:r8:8.13.25")
    }
}

plugins {
    id("com.android.application") version "8.7.3" apply false
    id("org.jetbrains.kotlin.android") version "2.4.0" apply false
}
