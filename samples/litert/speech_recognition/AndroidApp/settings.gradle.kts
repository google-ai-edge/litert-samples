pluginManagement {
  repositories {
    google {
      content {
        includeGroupByRegex("com\\.android.*")
        includeGroupByRegex("com\\.google.*")
        includeGroupByRegex("androidx.*")
      }
    }
    mavenCentral()
    gradlePluginPortal()
  }
}

plugins { id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0" }

dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
  repositories {
    google()
    mavenCentral()
    maven { url = uri("https://chaquo.com/maven") }
  }
}

rootProject.name = "Asr"

include(":app")

// Install litert_npu_runtime_libraries following
// https://developers.googleblog.com/unlocking-peak-performance-on-qualcomm-npu-with-litert/
// Each module is included only when its folder is there, so the app also builds without them.
val npuRuntimeModules =
  listOf(
    "runtime_strings",
    "google_tensor_runtime",
    "mediatek_runtime_v8",
    "mediatek_runtime_v9",
    "qualcomm_runtime_v69",
    "qualcomm_runtime_v73",
    "qualcomm_runtime_v75",
    "qualcomm_runtime_v79",
    "qualcomm_runtime_v81",
  )

for (module in npuRuntimeModules) {
  if (File(settingsDir, "litert_npu_runtime_libraries/$module").isDirectory) {
    include(":litert_npu_runtime_libraries:$module")
  }
}
