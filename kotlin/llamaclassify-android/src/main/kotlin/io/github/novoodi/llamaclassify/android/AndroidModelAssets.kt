package io.github.novoodi.llamaclassify.android

import android.content.Context
import java.io.File

object AndroidModelAssets {
    /**
     * Copies a bundled asset (e.g. `head.lchd`) into app-private filesDir so the C++ engine can open it by path.
     */
    fun extractAssetIfNeeded(context: Context, assetPath: String, targetName: String = assetPath): File {
        val dst = File(context.filesDir, targetName)
        dst.parentFile?.mkdirs()
        val bytes = context.assets.open(assetPath).use { it.readBytes() }
        if (!dst.exists() || dst.length() != bytes.size.toLong()) {
            dst.writeBytes(bytes)
        }
        return dst
    }
}
