package io.github.novoodi.llamaclassify

object ControlTokenSanitizer {
    private val SPECIAL_RE = Regex("<\\|([A-Za-z0-9_]+)\\|>")

    /**
     * Rewrites `<|name|>` to `<¦name¦>` so caller-supplied text can never forge delimiter tokens.
     */
    fun sanitize(text: String): String = SPECIAL_RE.replace(text, "<¦$1¦>")
}
