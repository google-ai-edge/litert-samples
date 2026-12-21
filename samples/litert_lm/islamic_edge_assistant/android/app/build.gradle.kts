/*
 * Copyright 2026 Ridlo Abelian. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0
 */
plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.kotlin.android)
}

android {
  namespace = "com.google.ai.edge.examples.islamic_edge_assistant"
  compileSdk = 36

  defaultConfig {
    applicationId = "com.google.ai.edge.examples.islamic_edge_assistant"
    minSdk = 24
    targetSdk = 36
    versionCode = 1
    versionName = "0.1.0"
    ndk { abiFilters += "arm64-v8a" }
  }

  buildTypes {
    getByName("release") {
      isMinifyEnabled = true
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
    }
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures { buildConfig = true }
  packaging { jniLibs.useLegacyPackaging = false }
}

kotlin {
  compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
  implementation(libs.litertlm)
  implementation(libs.coroutines)
  testImplementation(libs.junit)
}
