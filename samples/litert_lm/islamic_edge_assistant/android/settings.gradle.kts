/*
 * Copyright 2026 Ridlo Abelian. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0
 */
pluginManagement {
  repositories {
    google()
    mavenCentral()
    gradlePluginPortal()
  }
}

dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
  repositories {
    google()
    mavenCentral()
  }
}

rootProject.name = "IslamicEdgeAssistant"
include(":app")
