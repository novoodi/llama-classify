plugins {
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.9.0")
    testImplementation("junit:junit:4.13.2")
}

tasks.test {
    listOf(
        "llamaclassify.lib",
        "llamaclassify.testModel",
        "llamaclassify.testHead",
        "llamaclassify.testParity"
    ).forEach { key ->
        System.getProperty(key)?.let { systemProperty(key, it) }
    }
}
